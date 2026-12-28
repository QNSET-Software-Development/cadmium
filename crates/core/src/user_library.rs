//! The library as the user has it: the built-in materials and masks with the user's own, the
//! images those are made of, and material files (`.cdmat`) to keep or share them.
//!
//! A material file is written as a small Cadmium project: the material on the ball the previews
//! use, with its images and a card that names it ([`cadmium_document::MaterialCard`]). So it is
//! checked and brought up to date as projects are.

use crate::channels::{ChannelNames, settle};
use crate::graphs;
use crate::library::{
    ImageName, UserLibrary, UserMask, UserMaterial, instantiate_mask, instantiate_material,
    portable_layer, smart_masks, smart_materials,
};
use crate::material_preview::Subject;
use crate::materials::GROUPS;
use crate::session::{Level, Session};
use crate::shelf::Item;
use cadmium_document::{
    Command, Layer, LayerId, MaterialCard, MeshSource, Project, Resource, ResourceKind,
};
use cadmium_graph::Graph;
use cadmium_painting::{ImageLibrary, ResourceId};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// The extension of material files.
pub const EXTENSION: &str = "cdmat";

/// The groups of masks, and of the user's own things that name none.
pub const MASKS: &str = "Masks";
/// The groups of graphs, besides those among the masks.
pub const PATTERNS: &str = "Patterns";
pub const FILTERS: &str = "Filters";
pub const MY_MATERIALS: &str = "My materials";
pub const MY_MASKS: &str = "My masks";

/// A material or mask of the library, by its place in its list.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Entry {
    Material(usize),
    Mask(usize),
    MyMaterial(usize),
    MyMask(usize),
    /// A ready-made graph ([`crate::graphs::presets`]).
    Graph(usize),
}

impl Entry {
    pub fn is_mask(self) -> bool {
        match self {
            Entry::Mask(_) | Entry::MyMask(_) => true,
            Entry::Graph(k) => graphs::presets()
                .get(k)
                .is_some_and(|p| graphs::is_mask(&p.graph)),
            Entry::Material(_) | Entry::MyMaterial(_) => false,
        }
    }

    pub fn is_mine(self) -> bool {
        matches!(self, Entry::MyMaterial(_) | Entry::MyMask(_))
    }
}

/// The groups in the order they are shown, after the user's.
pub fn order() -> Vec<&'static str> {
    GROUPS
        .into_iter()
        .chain([PATTERNS, MASKS, FILTERS])
        .collect()
}

/// Everything in the library: the user's, then the built-in materials and masks.
pub fn entries(mine: &UserLibrary) -> Vec<Item<Entry>> {
    let item = |item, key: String, group: &str, name: &str, tags: &str| Item {
        item,
        key,
        group: group.to_owned(),
        text: format!("{name} {tags}"),
    };
    let my = mine.materials.iter().enumerate().map(|(k, m)| {
        let group = match m.group.trim() {
            "" => MY_MATERIALS,
            g => g,
        };
        let key = format!("mine/{}", m.name);
        item(Entry::MyMaterial(k), key, group, &m.name, &m.tags)
    });
    let my_masks = mine.masks.iter().enumerate().map(|(k, m)| {
        let key = format!("my mask/{}", m.name);
        item(Entry::MyMask(k), key, MY_MASKS, &m.name, &m.tags)
    });
    let (materials, masks) = (smart_materials(), smart_masks());
    let built = materials.iter().enumerate().map(|(k, m)| {
        item(
            Entry::Material(k),
            m.name.to_owned(),
            m.group,
            m.name,
            m.tags,
        )
    });
    let built_masks = masks.iter().enumerate().map(|(k, m)| {
        let key = format!("mask/{}", m.name);
        item(Entry::Mask(k), key, MASKS, m.name, "")
    });
    let made = graphs::presets().iter().enumerate().map(|(k, p)| {
        let key = format!("graph/{}", p.graph.name);
        item(Entry::Graph(k), key, &p.graph.group, &p.graph.name, p.tags)
    });
    let mut all: Vec<_> = my
        .chain(my_masks)
        .chain(built)
        .chain(built_masks)
        .chain(made)
        .collect();
    // (By group, the hand-built materials among the others.)
    let order = order();
    all.sort_by_key(|i| {
        order
            .iter()
            .position(|o| *o == i.group)
            .map_or(0, |p| p + 1)
    });
    all
}

/// The name and a line about `entry`.
pub fn about(entry: Entry, mine: &UserLibrary) -> Option<(String, String)> {
    let images = |n: usize| match n {
        0 => String::new(),
        1 => " One image.".into(),
        n => format!(" {n} images."),
    };
    let tagged = |tags: &str| match tags.trim() {
        "" => String::new(),
        t => format!(" ({t})"),
    };
    Some(match entry {
        Entry::Material(k) => {
            let m = smart_materials().into_iter().nth(k)?;
            (m.name.to_owned(), m.description.to_owned())
        }
        Entry::Mask(k) => {
            let masks = smart_masks();
            let m = masks.get(k)?;
            (m.name.to_owned(), m.description.to_owned())
        }
        Entry::Graph(k) => {
            let g = &graphs::presets().get(k)?.graph;
            (g.name.clone(), format!("{} A graph of nodes.", g.info))
        }
        Entry::MyMaterial(k) => {
            let m = mine.materials.get(k)?;
            let about = format!(
                "Your material{}.{}",
                tagged(&m.tags),
                images(m.images.len())
            );
            (m.name.clone(), about)
        }
        Entry::MyMask(k) => {
            let m = mine.masks.get(k)?;
            let n = m.mask.effects.len();
            let effects = if n == 1 { "effect" } else { "effects" };
            let about = format!(
                "Your mask{}, {n} {effects}.{}",
                tagged(&m.tags),
                images(m.images.len())
            );
            (m.name.clone(), about)
        }
    })
}

/// The images of the user's materials, by their content: files in a folder, or in memory when
/// there is none (a scripted run leaves the user's folders alone).
#[derive(Debug, Clone, Default)]
pub struct ImageStore {
    dir: Option<PathBuf>,
    held: HashMap<ResourceId, Arc<Vec<u8>>>,
}

impl ImageStore {
    pub fn in_folder(dir: PathBuf) -> ImageStore {
        ImageStore {
            dir: Some(dir),
            held: HashMap::new(),
        }
    }

    fn file(&self, id: ResourceId) -> Option<PathBuf> {
        Some(self.dir.as_ref()?.join(format!("{:016x}", id.0)))
    }

    fn put(&mut self, bytes: &[u8]) -> Result<(), String> {
        let id = ResourceId::of(bytes);
        let Some(file) = self.file(id) else {
            self.held.insert(id, Arc::new(bytes.to_vec()));
            return Ok(());
        };
        if self.get(id).is_some() {
            return Ok(());
        }
        if let Some(dir) = file.parent() {
            std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        }
        cadmium_project_io::write_atomic(bytes, &file).map_err(|e| e.to_string())
    }

    /// The image `id`, when it is there and whole.
    pub fn get(&self, id: ResourceId) -> Option<Vec<u8>> {
        let bytes = match self.file(id) {
            Some(file) => std::fs::read(file).ok()?,
            None => self.held.get(&id)?.as_ref().clone(),
        };
        (ResourceId::of(&bytes) == id).then_some(bytes)
    }

    fn remove(&mut self, id: ResourceId) {
        self.held.remove(&id);
        if let Some(file) = self.file(id) {
            // (Cadmium's own copy; one that is gone already is as well.)
            let _ = std::fs::remove_file(file);
        }
    }

    fn resources(&self, images: &[ImageName]) -> Vec<Resource> {
        images
            .iter()
            .filter_map(|i| Some(Resource::new(&i.name, ResourceKind::Image, self.get(i.id)?)))
            .collect()
    }
}

/// What a preview of `entry` is of, and how to read its images (on the preview's thread).
pub fn subject(
    entry: Entry,
    mine: &UserLibrary,
    store: &ImageStore,
) -> Option<(Subject, crate::material_preview::Images)> {
    let (subject, images) = match entry {
        Entry::Material(k) => (Subject::Built(smart_materials().into_iter().nth(k)?), None),
        Entry::Mask(k) => (Subject::BuiltMask(smart_masks().get(k)?.build), None),
        Entry::Graph(k) => (Subject::Graph(&graphs::presets().get(k)?.graph), None),
        Entry::MyMaterial(k) => {
            let m = mine.materials.get(k)?;
            let subject = Subject::Layer(Box::new(m.layer.clone()), m.graphs.clone());
            (subject, Some(m.images.clone()))
        }
        Entry::MyMask(k) => {
            let m = mine.masks.get(k)?;
            let subject = Subject::Mask(Box::new(m.mask.clone()), m.graphs.clone());
            (subject, Some(m.images.clone()))
        }
    };
    let images = images.filter(|i| !i.is_empty());
    let store = images.is_some().then(|| store.clone());
    Some((
        subject,
        Box::new(move || match (images, store) {
            (Some(names), Some(store)) => {
                let resources = store.resources(&names);
                let mut library = ImageLibrary::default();
                let all: Vec<&Resource> = resources.iter().collect();
                crate::workspace::decode_images(&all, &mut library);
                library
            }
            _ => ImageLibrary::default(),
        }),
    ))
}

/// What tells previews of the user's own things apart: it changes with what they are of.
pub fn preview_keys(mine: &UserLibrary) -> HashMap<Entry, String> {
    use std::hash::{DefaultHasher, Hash, Hasher};
    let key = |json: Result<String, serde_json::Error>| {
        let mut h = DefaultHasher::new();
        json.unwrap_or_default().hash(&mut h);
        format!("mine {:016x}", h.finish())
    };
    let materials = mine.materials.iter().enumerate();
    let masks = mine.masks.iter().enumerate();
    materials
        .map(|(k, m)| (Entry::MyMaterial(k), key(serde_json::to_string(&m.layer))))
        .chain(masks.map(|(k, m)| (Entry::MyMask(k), key(serde_json::to_string(&m.mask)))))
        .collect()
}

/// The images `layer`, its children and `used` graphs use.
fn images_of(layer: &Layer, used: &[Graph]) -> Vec<ResourceId> {
    let mut all = Default::default();
    graphs::images_with(layer, used, &mut all);
    let mut out: Vec<ResourceId> = all.into_iter().collect();
    out.sort_by_key(|i| i.0);
    out
}

fn names(resources: &[Resource]) -> Vec<ImageName> {
    resources
        .iter()
        .map(|r| ImageName {
            id: r.id,
            name: r.name.clone(),
        })
        .collect()
}

/// A layer by itself, as it travels: with its card, its images and its graphs.
#[derive(Debug, Clone, PartialEq)]
pub struct Travelling {
    pub card: MaterialCard,
    pub layer: Layer,
    pub images: Vec<Resource>,
    /// Each after those in it.
    pub graphs: Vec<Graph>,
    /// What the project's own channels among its channels are called.
    pub channel_names: ChannelNames,
}

impl Travelling {
    /// The project a material file is.
    fn project(&self) -> Result<Project, String> {
        let mut p = Project::new(
            MeshSource {
                path: "fixture:material_ball".into(),
                sha256: String::new(),
                uv_set: 0,
                embed: false,
                fold_uvs: false,
                cut_uvs: false,
            },
            ["material_ball".to_owned()],
            ["Ball".to_owned()],
            [1024; 2],
        );
        for resource in &self.images {
            p.apply(Command::AddResource {
                resource: resource.clone(),
            })
            .map_err(|e| e.to_string())?;
        }
        let mut layer = self.layer.clone();
        let new = graphs::bring_with(&mut p, &self.graphs, std::slice::from_mut(&mut layer));
        for g in new {
            p.apply(Command::SetGraph(Box::new(g)))
                .map_err(|e| e.to_string())?;
        }
        for (&channel, name) in &self.channel_names {
            let name = Some(name.clone());
            p.apply(Command::SetChannelName { channel, name })
                .map_err(|e| e.to_string())?;
        }
        crate::workspace::reassign_ids(&mut layer, &mut p);
        p.texture_sets[0].layers.clear();
        p.apply(Command::InsertLayer {
            set: p.texture_sets[0].id,
            parent: None,
            index: 0,
            layer,
        })
        .map_err(|e| e.to_string())?;
        p.material = Some(self.card.clone());
        Ok(p)
    }

    /// Writes it as a material file. (Where its images were on this computer stays out of it.)
    pub fn save(&self, path: &Path) -> Result<(), String> {
        let mut project = self.project()?;
        for r in &mut project.resources {
            r.source = None;
        }
        cadmium_project_io::save(&project, None, path).map_err(|e| e.to_string())
    }

    /// Reads a material file.
    pub fn load(path: &Path) -> Result<Travelling, String> {
        let project = cadmium_project_io::load(path)
            .map_err(|e| e.to_string())?
            .project;
        let card = project.material.clone().ok_or_else(|| {
            format!(
                "{} is a project, not a material: open it instead.",
                path.display()
            )
        })?;
        let top = project
            .texture_sets
            .first()
            .and_then(|s| s.layers.last())
            .ok_or_else(|| format!("{} holds no material.", path.display()))?;
        // (Strokes, had it been opened and painted on, belong to the ball.)
        let layer = portable_layer(top);
        if card.mask && layer.mask.is_none() {
            return Err(format!("{} holds no mask.", path.display()));
        }
        let graphs = graphs::used_by(&project, &layer);
        let used = images_of(&layer, &graphs);
        let one = std::slice::from_ref(&layer);
        let channel_names = crate::channels::names_for(&project, one, &graphs);
        let images = project
            .resources
            .into_iter()
            .filter(|r| used.contains(&r.id))
            // (Nor are files looked for that someone else's computer had.)
            .map(|r| Resource { source: None, ..r })
            .collect();
        Ok(Travelling {
            card,
            layer,
            images,
            graphs,
            channel_names,
        })
    }

    /// Whether `other` is the same thing, whatever the numbers of its layers.
    fn same_as(&self, other: &Travelling) -> bool {
        let layers = |t: &Travelling| {
            let p = t.project().ok()?;
            Some((p.texture_sets[0].layers.clone(), p.graphs, p.channel_names))
        };
        self.card.mask == other.card.mask && layers(self) == layers(other)
    }
}

/// `name`, or the first of "name 2", "name 3" ... that is not `taken`.
fn free_name(name: &str, taken: impl Fn(&str) -> bool) -> String {
    if !taken(name) {
        return name.to_owned();
    }
    (2..)
        .map(|k| format!("{name} {k}"))
        .find(|n| !taken(n))
        .unwrap_or_default()
}

impl Session {
    /// The selected layer (or its mask) as it travels.
    pub fn travelling(&self, layer: LayerId, card: MaterialCard) -> Result<Travelling, String> {
        let ws = self.ws.as_ref().ok_or("no project is open")?;
        let set = &ws.project.texture_sets[ws.active_set];
        let mut found = set.layer(layer).ok_or("no such layer")?.clone();
        ws.project.resolve(&mut found, 0);
        let found = &found;
        let kept = if card.mask {
            let mask = found.mask.clone().ok_or_else(|| {
                format!("\u{201c}{}\u{201d} has no mask to save.", found.props.name)
            })?;
            let mut holder = Layer::fill(layer, "Mask", Default::default());
            holder.mask = Some(mask);
            portable_layer(&holder)
        } else {
            portable_layer(found)
        };
        let graphs = graphs::used_by(&ws.project, &kept);
        let images = images_of(&kept, &graphs)
            .into_iter()
            .map(|id| {
                ws.project
                    .resource(id)
                    .cloned()
                    .ok_or("an image of the layer is missing")
            })
            .collect::<Result<_, _>>()?;
        let one = std::slice::from_ref(&kept);
        let channel_names = crate::channels::names_for(&ws.project, one, &graphs);
        Ok(Travelling {
            card,
            layer: kept,
            images,
            graphs,
            channel_names,
        })
    }

    /// Adds the material (or mask) to the user's library, in place of one of the same name.
    fn keep(&mut self, t: Travelling) -> Result<Entry, String> {
        for r in &t.images {
            self.library_images.put(&r.data)?;
        }
        let library = &mut self.settings.library;
        let name = t.card.name.trim().to_owned();
        let images = names(&t.images);
        let (before, entry) = if t.card.mask {
            let mask = t.layer.mask.ok_or("there is no mask")?;
            let before = library.masks.iter().find(|m| m.name == name);
            let before = before.map(|m| m.images.clone());
            library.add_mask(UserMask {
                name: name.clone(),
                tags: t.card.tags.trim().to_owned(),
                images,
                graphs: t.graphs,
                channel_names: t.channel_names,
                plugin: String::new(),
                mask,
            });
            let at = library.masks.iter().position(|m| m.name == name);
            (before, at.map(Entry::MyMask))
        } else {
            let before = library.materials.iter().find(|m| m.name == name);
            let before = before.map(|m| m.images.clone());
            library.add_material(UserMaterial {
                name: name.clone(),
                group: t.card.group.trim().to_owned(),
                tags: t.card.tags.trim().to_owned(),
                images,
                graphs: t.graphs,
                channel_names: t.channel_names,
                plugin: String::new(),
                layer: t.layer,
            });
            let at = library.materials.iter().position(|m| m.name == name);
            (before, at.map(Entry::MyMaterial))
        };
        self.drop_images(&before.unwrap_or_default());
        self.library_generation += 1;
        entry.ok_or_else(|| "it was not kept".to_owned())
    }

    /// Removes the library's copies of `images` that nothing in it uses any more.
    fn drop_images(&mut self, images: &[ImageName]) {
        let lib = &self.settings.library;
        let used = |id: ResourceId| {
            let materials = lib.materials.iter().flat_map(|m| &m.images);
            let masks = lib.masks.iter().flat_map(|m| &m.images);
            materials.chain(masks).any(|i| i.id == id)
        };
        let unused: Vec<ResourceId> = images.iter().map(|i| i.id).filter(|i| !used(*i)).collect();
        for id in unused {
            self.library_images.remove(id);
        }
    }

    /// Saves the selected layer (or its mask) to the user's library.
    pub fn save_to_library(&mut self, card: MaterialCard) -> Result<Entry, String> {
        if card.name.trim().is_empty() {
            return Err("Type a name first.".into());
        }
        let layer = self
            .ws
            .as_ref()
            .and_then(|ws| ws.active_layer)
            .ok_or("Select a layer to save it.")?;
        let t = self.travelling(layer, card)?;
        self.keep(t)
    }

    /// Adds `entry` to the project: a material above the selected layer (its layer is
    /// returned), a mask on it.
    pub fn use_library(&mut self, entry: Entry) -> Result<LayerId, String> {
        let library = &self.settings.library;
        let key = entries(library)
            .into_iter()
            .find(|i| i.item == entry)
            .map(|i| i.key);
        let ws = self.ws.as_mut().ok_or("Open a project first.")?;
        let target = ws.active_layer;
        let on = || target.ok_or("Select a layer to put the mask on.".to_owned());
        let gone = || "It is no longer in the library.".to_owned();
        let images = match entry {
            Entry::MyMaterial(k) => &library.materials.get(k).ok_or_else(gone)?.images[..],
            Entry::MyMask(k) => &library.masks.get(k).ok_or_else(gone)?.images[..],
            _ => &[],
        };
        let mut resources = Vec::new();
        for i in images {
            match ws.project.resource(i.id) {
                Some(r) if r.kind == ResourceKind::Image => {}
                Some(_) => {
                    return Err(format!(
                        "\u{201c}{}\u{201d} is already imported as a brush alpha.",
                        i.name
                    ));
                }
                None => {
                    let bytes = self.library_images.get(i.id).ok_or_else(|| {
                        format!(
                            "Its image \u{201c}{}\u{201d} is missing from the library.",
                            i.name
                        )
                    })?;
                    resources.push(Resource::new(&i.name, ResourceKind::Image, bytes));
                }
            }
        }
        let layer = match entry {
            Entry::Material(k) => {
                let m = smart_materials().into_iter().nth(k).ok_or_else(gone)?;
                let layer = m.build(&mut ws.project);
                let id = layer.id;
                ws.insert_layer(&format!("Insert {}", m.name), layer)?;
                id
            }
            Entry::MyMaterial(k) => {
                let m = library.materials.get(k).ok_or_else(gone)?;
                let mut layer = instantiate_material(m, &mut ws.project);
                let layers = std::slice::from_mut(&mut layer);
                let mut along = m.graphs.clone();
                let named = settle(&ws.project, &m.channel_names, layers, &mut along);
                let new = graphs::bring_with(&mut ws.project, &along, layers);
                let id = layer.id;
                let mut before = graphs::adding(resources, new);
                before.extend(named);
                ws.insert_layer_with(&format!("Insert {}", m.name), before, layer)?;
                id
            }
            Entry::Mask(k) => {
                let (target, masks) = (on()?, smart_masks());
                let m = masks.get(k).ok_or_else(gone)?;
                let mask = (m.build)(&mut ws.project);
                ws.set_mask(target, Some(mask), &format!("Smart mask {}", m.name), false)?;
                target
            }
            Entry::MyMask(k) => {
                let target = on()?;
                let m = library.masks.get(k).ok_or_else(gone)?;
                let mask = instantiate_mask(m, &mut ws.project);
                let mut holder = Layer::fill(LayerId(0), "", Default::default());
                holder.mask = Some(mask);
                let layers = std::slice::from_mut(&mut holder);
                let mut along = m.graphs.clone();
                let named = settle(&ws.project, &m.channel_names, layers, &mut along);
                let new = graphs::bring_with(&mut ws.project, &along, layers);
                let mask = holder.mask.ok_or("it has no mask")?;
                let mut before = graphs::adding(resources, new);
                before.extend(named);
                ws.set_mask_with(&format!("Smart mask {}", m.name), before, target, mask)?;
                target
            }
            Entry::Graph(k) => {
                let g = &graphs::presets().get(k).ok_or_else(gone)?.graph;
                if graphs::is_mask(g) {
                    let target = on()?;
                    let effect = ws.add_graph_effect(target, g)?;
                    ws.active_effect = Some(effect);
                    target
                } else {
                    ws.add_graph_layer(g, None)?
                }
            }
        };
        if let Some(key) = key {
            self.settings.library_shelf.used(key);
        }
        Ok(layer)
    }

    /// Inserts a material that is in no library (a mask goes on the selected layer).
    pub fn insert_travelling(&mut self, t: &Travelling) -> Result<LayerId, String> {
        let ws = self.ws.as_mut().ok_or("no project is open")?;
        let mut resources = Vec::new();
        for r in &t.images {
            match ws.project.resource(r.id) {
                Some(old) if old.kind == ResourceKind::Image => {}
                Some(_) => {
                    return Err(format!(
                        "\u{201c}{}\u{201d} is already imported as a brush alpha.",
                        r.name
                    ));
                }
                None => resources.push(r.clone()),
            }
        }
        let mut layer = t.layer.clone();
        crate::workspace::reassign_ids(&mut layer, &mut ws.project);
        let layers = std::slice::from_mut(&mut layer);
        let mut along = t.graphs.clone();
        let named = settle(&ws.project, &t.channel_names, layers, &mut along);
        let new = graphs::bring_with(&mut ws.project, &along, layers);
        let mut before = graphs::adding(resources, new);
        before.extend(named);
        if t.card.mask {
            let target = ws.active_layer.ok_or("no layer is selected")?;
            let mask = layer.mask.ok_or("the file holds no mask")?;
            ws.set_mask_with(&format!("Mask {}", t.card.name), before, target, mask)?;
            return Ok(target);
        }
        layer.props.name.clone_from(&t.card.name);
        let id = layer.id;
        ws.insert_layer_with(&format!("Insert {}", t.card.name), before, layer)?;
        Ok(id)
    }

    /// Puts the materials and masks of plugins (their id, their name and the file) into the
    /// library, and takes those out that are no longer theirs. What could not be read is said.
    pub(crate) fn sync_plugin_materials(
        &mut self,
        files: &[(String, String, PathBuf)],
    ) -> Vec<String> {
        // (A file that changes is another.)
        let stamp = |f: &Path| {
            let changed = std::fs::metadata(f).and_then(|m| m.modified()).ok()?;
            let since = changed.duration_since(std::time::UNIX_EPOCH).ok()?;
            Some(since.as_millis())
        };
        let wanted: Vec<(String, &String, &PathBuf)> = files
            .iter()
            .map(|(id, name, f)| {
                let file = f.file_name().unwrap_or_default().to_string_lossy();
                let key = format!("{id}/{file} {}", stamp(f).unwrap_or_default());
                (key, name, f)
            })
            .collect();
        let gone =
            |plugin: &String| !plugin.is_empty() && !wanted.iter().any(|(key, _, _)| key == plugin);
        let library = &self.settings.library;
        let count = library.materials.len();
        let old: Vec<Entry> = (0..count)
            .filter(|&k| gone(&library.materials[k].plugin))
            .map(Entry::MyMaterial)
            .chain(
                (0..library.masks.len())
                    .filter(|&k| gone(&library.masks[k].plugin))
                    .map(Entry::MyMask),
            )
            .collect();
        // (From the last, so the places of the others stay.)
        for entry in old.into_iter().rev() {
            self.take_out(entry);
        }
        let mut said = Vec::new();
        for (key, plugin, file) in &wanted {
            let library = &self.settings.library;
            let there = library.materials.iter().any(|m| m.plugin == *key)
                || library.masks.iter().any(|m| m.plugin == *key);
            if there {
                continue;
            }
            let kept = Travelling::load(file).and_then(|mut t| {
                let library = &self.settings.library;
                if t.card.name.trim().is_empty() {
                    let stem = file.file_stem().unwrap_or_default();
                    t.card.name = stem.to_string_lossy().into_owned();
                }
                if t.card.group.trim().is_empty() {
                    t.card.group.clone_from(plugin);
                }
                // (Never in the place of one of the user's.)
                t.card.name = free_name(t.card.name.trim(), |n| match t.card.mask {
                    true => library.masks.iter().any(|m| m.name == n),
                    false => library.materials.iter().any(|m| m.name == n),
                });
                self.keep(t)
            });
            let library = &mut self.settings.library;
            match kept {
                Ok(Entry::MyMaterial(k)) => library.materials[k].plugin.clone_from(key),
                Ok(Entry::MyMask(k)) => library.masks[k].plugin.clone_from(key),
                Ok(_) => {}
                Err(e) => said.push(format!("{plugin}: {}: {e}", file.display())),
            }
        }
        said
    }

    /// Takes one of the user's own things out of the library.
    pub fn delete_from_library(&mut self, entry: Entry) -> Option<String> {
        let library = &self.settings.library;
        let plugin = match entry {
            Entry::MyMaterial(k) => library.materials.get(k).map(|m| m.plugin.as_str()),
            Entry::MyMask(k) => library.masks.get(k).map(|m| m.plugin.as_str()),
            _ => None,
        };
        if let Some((id, _)) = plugin.and_then(|p| p.split_once('/')) {
            let text = format!(
                "Part of the plugin \u{201c}{id}\u{201d}. Turn the plugin off to remove it."
            );
            self.notify(Level::Info, text);
            return None;
        }
        self.take_out(entry)
    }

    fn take_out(&mut self, entry: Entry) -> Option<String> {
        let library = &mut self.settings.library;
        let (name, key, images) = match entry {
            Entry::MyMaterial(k) if k < library.materials.len() => {
                let m = library.materials.remove(k);
                (m.name.clone(), format!("mine/{}", m.name), m.images)
            }
            Entry::MyMask(k) if k < library.masks.len() => {
                let m = library.masks.remove(k);
                (m.name.clone(), format!("my mask/{}", m.name), m.images)
            }
            _ => return None,
        };
        let shelf = &mut self.settings.library_shelf;
        shelf.recent.retain(|k| *k != key);
        shelf.favourites.retain(|k| *k != key);
        self.drop_images(&images);
        self.library_generation += 1;
        Some(name)
    }

    /// `entry` as it travels: one of the user's own things, with its images.
    fn packed(&self, entry: Entry) -> Result<Travelling, String> {
        let library = &self.settings.library;
        let gone = || "It is no longer in the library.".to_owned();
        let (card, layer, images, along) = match entry {
            Entry::MyMaterial(k) => {
                let m = library.materials.get(k).ok_or_else(gone)?;
                let card = MaterialCard {
                    name: m.name.clone(),
                    group: m.group.clone(),
                    tags: m.tags.clone(),
                    mask: false,
                };
                let along = (&m.graphs, &m.channel_names);
                (card, m.layer.clone(), &m.images, along)
            }
            Entry::MyMask(k) => {
                let m = library.masks.get(k).ok_or_else(gone)?;
                let card = MaterialCard {
                    name: m.name.clone(),
                    group: String::new(),
                    tags: m.tags.clone(),
                    mask: true,
                };
                let mut holder = Layer::fill(LayerId(0), "Mask", Default::default());
                holder.mask = Some(m.mask.clone());
                (card, holder, &m.images, (&m.graphs, &m.channel_names))
            }
            _ => return Err("Built-in materials are in every copy of Cadmium.".into()),
        };
        let resources = self.library_images.resources(images);
        if resources.len() < images.len() {
            return Err(format!(
                "An image of \u{201c}{}\u{201d} is missing.",
                card.name
            ));
        }
        Ok(Travelling {
            card,
            layer,
            images: resources,
            graphs: along.0.clone(),
            channel_names: along.1.clone(),
        })
    }

    /// Writes one of the user's own things to a material file.
    pub fn export_from_library(&self, entry: Entry, path: &Path) -> Result<(), String> {
        self.packed(entry)?.save(path)
    }

    /// Adds a material file to the library, under a name that is free; `None` when the same
    /// thing is in it already.
    pub fn import_to_library(&mut self, path: &Path) -> Result<Option<Entry>, String> {
        let mut t = Travelling::load(path)?;
        if t.card.name.trim().is_empty() {
            t.card.name = path
                .file_stem()
                .map_or("Material".into(), |s| s.to_string_lossy().into_owned());
        }
        let library = &self.settings.library;
        let (of, count): (fn(usize) -> Entry, usize) = if t.card.mask {
            (Entry::MyMask, library.masks.len())
        } else {
            (Entry::MyMaterial, library.materials.len())
        };
        let had = (0..count)
            .filter_map(|k| self.packed(of(k)).ok())
            .any(|other| other.same_as(&t));
        if had {
            return Ok(None);
        }
        t.card.name = free_name(t.card.name.trim(), |n| {
            if t.card.mask {
                library.masks.iter().any(|m| m.name == n)
            } else {
                library.materials.iter().any(|m| m.name == n)
            }
        });
        self.keep(t).map(Some)
    }

    /// Asks where to write one of the user's own things.
    pub fn export_library_dialog(&mut self, entry: Entry) {
        let Some((name, _)) = about(entry, &self.settings.library) else {
            return;
        };
        let safe: String = name
            .chars()
            .map(|c| if "\\/:*?\"<>|".contains(c) { '-' } else { c })
            .collect();
        let Some(path) = crate::dialog::FileDialog::new()
            .set_title("Export material")
            .add_filter("Cadmium material", &[EXTENSION])
            .set_file_name(format!("{safe}.{EXTENSION}"))
            .save_file()
        else {
            return;
        };
        match self.export_from_library(entry, &path) {
            Ok(()) => self.notify(Level::Success, format!("Wrote {}", path.display())),
            Err(e) => self.notify(
                Level::Error,
                format!("\u{201c}{name}\u{201d} was not exported: {e}"),
            ),
        }
    }

    /// Asks for material files and adds them to the library.
    pub fn import_library_dialog(&mut self) -> Option<Entry> {
        let paths = crate::dialog::FileDialog::new()
            .set_title("Add materials to the library")
            .add_filter("Cadmium materials", &[EXTENSION])
            .pick_files()?;
        self.import_library_files(&paths)
    }

    /// Adds material files to the library; returns the last one added.
    pub fn import_library_files(&mut self, paths: &[PathBuf]) -> Option<Entry> {
        let mut added = None;
        for path in paths {
            let file = path.file_name().unwrap_or_default().to_string_lossy();
            match self.import_to_library(path) {
                Ok(Some(entry)) => {
                    let name = about(entry, &self.settings.library).map_or(String::new(), |a| a.0);
                    self.notify(
                        Level::Success,
                        format!("Added \u{201c}{name}\u{201d} to the library"),
                    );
                    added = Some(entry);
                }
                Ok(None) => self.notify(Level::Info, format!("{file} is in the library already")),
                Err(e) => self.notify(Level::Error, format!("{file} was not added: {e}")),
            }
        }
        added
    }
}

/// Whether `path` names a material file.
pub fn is_material_file(path: &Path) -> bool {
    path.extension()
        .is_some_and(|e| e.eq_ignore_ascii_case(EXTENSION))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shelf::filters;
    use crate::workspace::Workspace;
    use cadmium_document::{Mask, MaskBase, MaskEffect};
    use cadmium_image_io::{RawImage, RawPixels, encode_png_raw};
    use cadmium_material::Channel;
    use cadmium_painting::{SurfaceTexture, TexturePlacement, TextureSource};

    fn session(dir: Option<&Path>) -> Session {
        let mut s = Session::new(None, String::new(), Default::default(), Arc::new(|| {}));
        if let Some(d) = dir {
            s.library_images = ImageStore::in_folder(d.join("library"));
        }
        s.ws = Some(Workspace::new_project("fixture:cube", 64).expect("workspace"));
        s
    }

    fn png(color: [u8; 3]) -> Vec<u8> {
        encode_png_raw(&RawImage {
            width: 2,
            height: 2,
            components: 3,
            pixels: RawPixels::U8(color.repeat(4)),
        })
        .expect("png")
    }

    fn card(name: &str, mask: bool) -> MaterialCard {
        MaterialCard {
            name: name.into(),
            group: if mask { "" } else { "Set dressing" }.into(),
            tags: "wet green".into(),
            mask,
        }
    }

    /// A project with a material of two images, masked by a third.
    fn with_pictures(s: &mut Session) -> LayerId {
        let ws = s.ws.as_mut().expect("ws");
        let files = vec![
            ("Slime_Color".to_owned(), png([20, 200, 40])),
            ("Slime_Roughness".to_owned(), png([60; 3])),
        ];
        ws.add_material_of(files, None, TexturePlacement::triplanar(0.25))
            .expect("a material");
        let layer = ws.active_layer.expect("selected");
        let bytes = png([250; 3]);
        let source = TextureSource::Image(ResourceId::of(&bytes));
        let mut mask = Mask::new(MaskBase::Black);
        let id = ws.new_id();
        let texture = SurfaceTexture::new(source);
        mask.effects.push(MaskEffect::texture(
            id,
            texture,
            TexturePlacement::triplanar(0.5),
        ));
        let resource = Resource::new("Drips", ResourceKind::Image, bytes);
        ws.set_mask_with("Mask", vec![Command::AddResource { resource }], layer, mask)
            .expect("a mask");
        layer
    }

    #[test]
    fn saved_materials_bring_their_images_into_other_projects() {
        let dir = tempfile::tempdir().expect("dir");
        for folder in [Some(dir.path()), None] {
            let mut s = session(folder);
            with_pictures(&mut s);
            let saved = s.save_to_library(card(" Slime ", false)).expect("saved");
            let mask = s.save_to_library(card("Drips", true)).expect("saved");
            assert_eq!((saved, mask), (Entry::MyMaterial(0), Entry::MyMask(0)));
            let lib = &s.settings.library;
            assert_eq!(lib.materials[0].images.len(), 3);
            assert_eq!(lib.masks[0].images.len(), 1);
            let files = |d: &Path| std::fs::read_dir(d.join("library")).map_or(0, |d| d.count());
            if let Some(d) = folder {
                assert_eq!(files(d), 3, "each image once");
            }

            // Another project has none of them; one undo step takes all of it away again.
            s.ws = Some(Workspace::new_project("fixture:uv_sphere", 64).expect("workspace"));
            let layer = s.use_library(saved).expect("inserted");
            let ws = s.ws.as_mut().expect("ws");
            assert_eq!(ws.project.resources.len(), 3);
            assert_eq!(ws.active_layer, Some(layer));
            let found = ws.project.texture_sets[0].layer(layer).expect("layer");
            assert_eq!(images_of(found, &[]).len(), 3);
            let set = &ws.project.texture_sets[0];
            let c = ws.evaluators[0].composite(set, Channel::BaseColor)[64 * 32 + 32];
            assert!(c.y > c.x, "its picture shows: {c}");
            assert_eq!(ws.undo().as_deref(), Some("Insert Slime"));
            assert!(ws.project.resources.is_empty());
            // A mask goes on the selected layer.
            let below = ws.project.texture_sets[0].layers[0].id;
            ws.active_layer = None;
            assert!(s.use_library(mask).is_err());
            s.ws.as_mut().expect("ws").active_layer = Some(below);
            assert_eq!(s.use_library(mask), Ok(below));
            assert_eq!(
                s.settings.library_shelf.recent,
                ["my mask/Drips", "mine/Slime"]
            );

            // Deleting one leaves what the other uses.
            assert_eq!(s.delete_from_library(saved).as_deref(), Some("Slime"));
            assert_eq!(s.settings.library_shelf.recent, ["my mask/Drips"]);
            let image = s.settings.library.masks[0].images[0].id;
            assert!(s.library_images.get(image).is_some());
            assert_eq!(s.delete_from_library(mask).as_deref(), Some("Drips"));
            assert!(s.library_images.get(image).is_none());
            if let Some(d) = folder {
                assert_eq!(files(d), 0);
            }
            assert_eq!(s.delete_from_library(Entry::Material(0)), None);
        }
    }

    #[test]
    fn materials_bring_their_graphs_along() {
        use cadmium_graph::{Input, NodeKind};
        let dir = tempfile::tempdir().expect("dir");
        let mut s = session(Some(dir.path()));
        let ws = s.ws.as_mut().expect("ws");
        // A graph with an image, inside another one, on a layer; a ready-made one on its mask.
        let mut picture = Resource::new("Moss", ResourceKind::Image, png([20, 200, 40]));
        let image = picture.id;
        let from = cadmium_document::FileSource {
            path: "C:/Users/someone/moss.png".into(),
            hash: image,
            read_as: Default::default(),
            space: Default::default(),
        };
        picture.source = Some(from.clone());
        ws.execute("Image", Command::AddResource { resource: picture })
            .expect("added");
        let mut inner = cadmium_graph::Graph::new(cadmium_graph::GraphId(0), "Moss picture");
        let shown = inner.add(
            NodeKind::Image {
                texture: SurfaceTexture::new(TextureSource::Image(image)),
                repeats: 1.0,
                normal: false,
            },
            [0.0; 2],
        );
        let channel = Some(Channel::BaseColor);
        let end = inner.add(NodeKind::Output { channel }, [200.0, 0.0]);
        let wire = |g: &mut cadmium_graph::Graph, to, from: Input| {
            let n = g.node_mut(to).expect("there");
            n.inputs.insert("value".into(), from);
        };
        wire(&mut inner, end, Input::link(shown, ""));
        let inner = ws.add_graph(inner).expect("added");
        let mut outer = cadmium_graph::Graph::new(cadmium_graph::GraphId(0), "Mossy");
        let node = outer.add(NodeKind::Graph { graph: inner }, [0.0; 2]);
        let end = outer.add(NodeKind::Output { channel }, [200.0, 0.0]);
        wire(&mut outer, end, Input::link(node, "base_color"));
        let outer = ws.add_graph(outer).expect("added");
        let outer = ws.project.graph(outer).expect("there").clone();
        let layer = ws.add_graph_layer(&outer, None).expect("a layer");
        let grunge = crate::graphs::preset("Grunge").expect("there");
        ws.add_graph_effect(layer, grunge).expect("an effect");
        let color = |ws: &Workspace| ws.evaluators[0].composite(ws.stack(0), Channel::BaseColor);
        let looks = color(ws);
        ws.active_layer = Some(layer);
        let saved = s.save_to_library(card("Moss", false)).expect("saved");
        assert_eq!(s.settings.library.materials[0].graphs.len(), 3);
        assert_eq!(s.settings.library.materials[0].images.len(), 1);
        // Written straight from the project: where its image was stays out of the file; and what a
        // file says of that all the same is not taken over.
        let t = s.travelling(layer, card("Moss", false)).expect("travels");
        let straight = dir.path().join("Straight.cdmat");
        t.save(&straight).expect("written");
        let mut p = cadmium_project_io::load(&straight).expect("read").project;
        assert!(p.resources.len() == 1 && p.resources[0].source.is_none());
        p.resources[0].source = Some(from.clone());
        cadmium_project_io::save(&p, None, &straight).expect("written");
        let back = Travelling::load(&straight).expect("read");
        assert!(back.images.len() == 1 && back.images[0].source.is_none());
        // To a file, into another library, into another project: the same picture.
        let file = dir.path().join("Moss.cdmat");
        s.export_from_library(saved, &file).expect("written");
        let mut other = session(None);
        let ws = other.ws.as_mut().expect("ws");
        // (It has graphs of its own: the numbers are not the same.)
        let own = crate::graphs::preset("Marble").expect("there");
        let there = ws.add_graph_layer(own, None).expect("a layer");
        ws.delete_layers(&[there]).expect("gone");
        let entry = other
            .import_to_library(&file)
            .expect("read")
            .expect("an entry");
        other.use_library(entry).expect("inserted");
        let ws = other.ws.as_mut().expect("ws");
        assert_eq!(ws.project.graphs.len(), 4);
        ws.project.validate().expect("valid");
        assert_eq!(color(ws), looks);
        // Again, nothing more comes with it; one step takes each away.
        other.use_library(entry).expect("inserted");
        let ws = other.ws.as_mut().expect("ws");
        assert_eq!(ws.project.graphs.len(), 4);
        ws.undo();
        ws.undo();
        assert_eq!(ws.project.graphs.len(), 1);
        assert!(ws.project.resources.is_empty());
        // The saved mask alone, on another layer.
        s.ws.as_mut().expect("ws").active_layer = Some(layer);
        let mask = s.save_to_library(card("Grime", true)).expect("saved");
        assert_eq!(s.settings.library.masks[0].graphs.len(), 1);
        s.ws = Some(Workspace::new_project("fixture:cube", 64).expect("workspace"));
        let ws = s.ws.as_mut().expect("ws");
        ws.active_layer = Some(ws.project.texture_sets[0].layers[0].id);
        s.use_library(mask).expect("put on");
        assert_eq!(s.ws.as_ref().expect("ws").project.graphs.len(), 1);
    }

    #[test]
    fn material_files_carry_a_material_to_another_library() {
        let dir = tempfile::tempdir().expect("dir");
        let file = dir.path().join("Slime.cdmat");
        let mut s = session(None);
        with_pictures(&mut s);
        let saved = s.save_to_library(card("Slime", false)).expect("saved");
        s.export_from_library(saved, &file).expect("written");
        assert!(is_material_file(&file));
        // It is in this library already.
        assert_eq!(s.import_to_library(&file), Ok(None));

        let mut other = session(None);
        assert_eq!(other.import_to_library(&file), Ok(Some(saved)));
        let m = &other.settings.library.materials[0];
        assert_eq!(
            (m.name.as_str(), m.group.as_str(), m.tags.as_str()),
            ("Slime", "Set dressing", "wet green")
        );
        other.use_library(saved).expect("inserted");
        assert_eq!(other.ws.as_ref().expect("ws").project.resources.len(), 3);
        // Something else of that name does not take its place.
        other
            .ws
            .as_mut()
            .expect("ws")
            .add_layer(true)
            .expect("fill");
        let second = other.save_to_library(card("Plain", false)).expect("saved");
        let plain = dir.path().join("Plain.cdmat");
        other.export_from_library(second, &plain).expect("written");
        other.settings.library.materials[1].name = "Else".into();
        other.settings.library.materials[0].name = "Plain".into();
        other.settings.library.materials.remove(1);
        assert!(other.import_to_library(&plain).is_ok_and(|e| e.is_some()));
        let names: Vec<_> = other
            .settings
            .library
            .materials
            .iter()
            .map(|m| &m.name)
            .collect();
        assert_eq!(names, ["Plain", "Plain 2"]);

        // It is a project, with the material on the ball; other projects are no materials.
        let (ws, _) = Workspace::open_project(&file).expect("opens");
        assert_eq!(ws.project.texture_sets[0].layers.len(), 1);
        let project = dir.path().join("p.cdproj");
        let p = &other.ws.as_ref().expect("ws").project;
        cadmium_project_io::save(p, None, &project).expect("saved");
        let e = other.import_to_library(&project).expect_err("no material");
        assert!(e.contains("is a project"), "{e}");
        std::fs::write(&plain, b"nonsense").expect("write");
        assert!(other.import_to_library(&plain).is_err());
    }

    #[test]
    fn a_missing_image_is_told_and_nothing_is_inserted() {
        let dir = tempfile::tempdir().expect("dir");
        let mut s = session(Some(dir.path()));
        with_pictures(&mut s);
        let saved = s.save_to_library(card("Slime", false)).expect("saved");
        let id = s.settings.library.materials[0].images[0].id;
        // (Damaged: what is read back is not that image.)
        let file = s.library_images.file(id).expect("a file");
        std::fs::write(file, b"something else").expect("write");
        s.ws = Some(Workspace::new_project("fixture:cube", 64).expect("workspace"));
        let e = s.use_library(saved).expect_err("missing");
        assert!(e.contains("is missing"), "{e}");
        assert_eq!(
            s.ws.as_ref().expect("ws").project.texture_sets[0]
                .layers
                .len(),
            1
        );
        assert!(
            s.export_from_library(saved, &dir.path().join("x.cdmat"))
                .is_err()
        );
    }

    #[test]
    fn the_shelf_finds_materials_by_name_group_and_tags() {
        let mut s = session(None);
        with_pictures(&mut s);
        s.save_to_library(card("Slime", false)).expect("saved");
        s.save_to_library(card("Drips", true)).expect("saved");
        let items = entries(&s.settings.library);
        let ready = smart_materials().len() + smart_masks().len();
        let total = ready + crate::graphs::presets().len() + 2;
        assert_eq!(items.len(), total);
        let mut keys: Vec<_> = items.iter().map(|i| i.key.clone()).collect();
        keys.sort();
        keys.dedup();
        assert_eq!(keys.len(), total, "keys are different");
        assert!(
            items
                .iter()
                .all(|i| about(i.item, &s.settings.library).is_some())
        );
        let filters = filters(&items, &order());
        assert_eq!(
            filters[..5],
            ["All", "Favorites", "Used last", "Set dressing", MY_MASKS]
        );
        assert_eq!(filters.last().map(String::as_str), Some(FILTERS));
        assert!(filters.iter().any(|f| f == MASKS) && filters.iter().any(|f| f == PATTERNS));

        let shelf = &mut s.settings.library_shelf;
        let found = |shelf: &crate::shelf::Shelf, text: &str| -> Vec<String> {
            let shown = shelf.shown(&items, text);
            let all = shown.into_iter().flat_map(|(_, list)| list);
            all.filter_map(|e| Some(about(e, &s.settings.library)?.0))
                .collect()
        };
        // (Read before the shelf changes: the closure borrows the settings.)
        let mut copy = shelf.clone();
        assert_eq!(found(&copy, "green wet"), ["Slime", "Drips"]);
        assert_eq!(
            found(&copy, "ceramic bathroom"),
            ["White Tiles", "Blue Tiles", "Floor Tiles"]
        );
        assert_eq!(found(&copy, "wood floor")[0], "Floor Boards");
        assert!(found(&copy, "wood nothing").is_empty());
        copy.toggle_favourite("Gold");
        copy.choose(&filters, 1);
        assert_eq!(found(&copy, ""), ["Gold"]);
        copy.choose(&filters, 0);
        assert_eq!(found(&copy, "").len(), total);
        let wood = filters.iter().position(|f| f == "Wood").expect("wood");
        copy.choose(&filters, wood);
        assert!(found(&copy, "").len() >= 7 && found(&copy, "gold").is_empty());
    }
}
