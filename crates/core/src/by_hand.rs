//! UVs by hand: marking seams on the model, and moving, turning and sizing islands in the 2D view.

use crate::session::{Level, Session};
use crate::uvs::UvReport;
use crate::viewport::{Button, PointerFrame};
use crate::workspace::{Hit, Workspace};
use cadmium_document::{Command, MadeUvs, ObjectSeams, ObjectUvs};
use cadmium_mesh::UvIslands;
use cadmium_mesh::unwrap::{Edge, EdgeGraph, Seams, UnwrapSettings};
use glam::{Affine2, Vec2};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

/// What is done by hand at the moment.
#[derive(Debug)]
pub enum ByHand {
    Seams(SeamTool),
    Islands(Box<Arranging>),
}

#[derive(Debug, Default)]
pub struct SeamTool {
    /// The edge marked last: the shortest way to another starts there.
    last: Option<Edge>,
}

/// The model's edges, of which model and which of its layouts.
pub(crate) type Edges = Option<((u64, u64), Arc<EdgeGraph>)>;

/// What the 3D view shows of the seams: of which model, those marked, and the one pointed at.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ShownSeams {
    model: u64,
    seams: Vec<ObjectSeams>,
    pointed: Option<Edge>,
}

/// What seams are marked along at once.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SeamsAlong {
    /// Edges as sharp as the setting for hard surfaces says.
    Sharp,
    /// Where the UV islands end now.
    Borders,
    /// Nothing: all marks are taken away.
    None,
}

/// UV islands being laid out by hand. Coordinates are those of the whole texture, in its widths
/// both ways, so that what is turned keeps its shape.
#[derive(Debug)]
pub struct Arranging {
    pub set: usize,
    model: (u64, u64),
    /// The texture's height in its widths.
    aspect: f32,
    /// Where they may lie: the texture, or each of its UDIM tiles.
    cells: Vec<[Vec2; 2]>,
    islands: Vec<Island>,
    pub selected: BTreeSet<usize>,
    drag: Option<Drag>,
    /// Where they lay before each change.
    before: Vec<Vec<Affine2>>,
}

#[derive(Debug)]
struct Island {
    triangles: Vec<u32>,
    border: Vec<[Vec2; 2]>,
    lo: Vec2,
    hi: Vec2,
    at: Affine2,
}

/// What is dragged, and from where.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Grip {
    Move,
    /// A corner of the box: away from the one across, `about`.
    Size {
        about: Vec2,
    },
    Turn {
        about: Vec2,
    },
}

#[derive(Debug)]
struct Drag {
    grip: Grip,
    from: Vec2,
    before: Vec<Affine2>,
}

/// What the 2D view draws of islands that are arranged, in texture coordinates.
#[derive(Debug, Default, PartialEq)]
pub struct Arranged {
    pub others: Vec<[Vec2; 2]>,
    pub selected: Vec<[Vec2; 2]>,
    /// The box around those selected.
    pub bounds: Option<[Vec2; 2]>,
}

/// How far (in screen points) the handle that turns is above the box.
pub const TURN_HANDLE: f32 = 26.0;
const GRAB: f32 = 9.0;

/// How high the texture of Texture Set `set` is for its width.
fn aspect_of(ws: &Workspace, set: usize) -> f32 {
    let map = ws.evaluators[set].map();
    map.height() as f32 / map.width().max(1) as f32
}

impl Arranging {
    fn new(ws: &Workspace, set: usize, model: (u64, u64)) -> Arranging {
        let surface = &ws.surface;
        let material = ws.evaluators[set].material();
        let aspect = aspect_of(ws, set);
        let found = UvIslands::find(surface);
        let mut by: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
        for (t, &island) in found.of.iter().enumerate() {
            if surface.triangle_material[t] == material {
                by.entry(island).or_default().push(t as u32);
            }
        }
        let wide = Vec2::new(1.0, aspect);
        let islands = by
            .into_values()
            .map(|triangles| {
                let corners = triangles.iter().flat_map(|&t| surface.triangle_uvs(t));
                let (lo, hi) = corners.fold((Vec2::INFINITY, Vec2::NEG_INFINITY), |(lo, hi), p| {
                    (lo.min(p * wide), hi.max(p * wide))
                });
                let border = ws.uv_outline(&triangles, usize::MAX);
                Island {
                    border: border.iter().map(|e| e.map(|p| p * wide)).collect(),
                    triangles,
                    lo,
                    hi,
                    at: Affine2::IDENTITY,
                }
            })
            .collect();
        let cells = match ws.udim_layout(set) {
            None => vec![[Vec2::ZERO, wide]],
            Some(l) => (0..l.tiles.len())
                .map(|k| {
                    let [x, y, w, h] = l.tile_fraction(k);
                    [Vec2::new(x, y) * wide, Vec2::new(x + w, y + h) * wide]
                })
                .collect(),
        };
        Arranging {
            set,
            model,
            aspect,
            cells,
            islands,
            selected: BTreeSet::new(),
            drag: None,
            before: Vec::new(),
        }
    }

    fn wide(&self) -> Vec2 {
        Vec2::new(1.0, self.aspect)
    }

    /// The box around `which`, where they lie now.
    fn bounds(&self, which: impl Iterator<Item = usize>) -> Option<[Vec2; 2]> {
        let points = which.filter_map(|i| self.islands.get(i)).flat_map(|i| {
            let at = i.at;
            i.border
                .iter()
                .flatten()
                .map(move |p| at.transform_point2(*p))
        });
        let (lo, hi) = points.fold((Vec2::INFINITY, Vec2::NEG_INFINITY), |(lo, hi), p| {
            (lo.min(p), hi.max(p))
        });
        (lo.x <= hi.x).then_some([lo, hi])
    }

    fn placed(&self) -> Vec<Affine2> {
        self.islands.iter().map(|i| i.at).collect()
    }

    /// Whether anything lies elsewhere than it did.
    pub fn changed(&self) -> bool {
        self.islands.iter().any(|i| i.at != Affine2::IDENTITY)
    }

    /// The island at `p`: a selected one first.
    fn island_at(&self, ws: &Workspace, p: Vec2) -> Option<usize> {
        let wide = self.wide();
        let on = |k: usize| {
            let island = &self.islands[k];
            let q = island.at.inverse().transform_point2(p);
            let within = q.cmpge(island.lo).all() && q.cmple(island.hi).all();
            within
                && island.triangles.iter().any(|&t| {
                    let corners = ws.surface.triangle_uvs(t).map(|c| c * wide);
                    cadmium_mesh::uv_raster::barycentric(q, corners)
                        .is_some_and(|w| w.min_element() >= -1e-4)
                })
        };
        let first = self.selected.iter().copied();
        first.chain(0..self.islands.len()).find(|&k| on(k))
    }

    /// Lays `change` after what each selected island had `before`, and keeps them in the texture.
    fn lay(&mut self, before: &[Affine2], change: Affine2) {
        for &k in &self.selected {
            self.islands[k].at = change * before[k];
        }
        // (Together in the one square; each in the tile it is over where there are several.)
        let together: Vec<Vec<usize>> = match self.cells.len() {
            1 => vec![self.selected.iter().copied().collect()],
            _ => self.selected.iter().map(|&k| vec![k]).collect(),
        };
        for some in together {
            let Some([lo, hi]) = self.bounds(some.iter().copied()) else {
                continue;
            };
            let [from, to] = self.cells[self.cell_of((lo + hi) * 0.5)];
            let room = to - from;
            // (What is larger is made to fit.)
            let most = (room / (hi - lo).max(Vec2::splat(1e-9)))
                .min_element()
                .min(1.0);
            let size = (hi - lo) * most;
            let to = lo.clamp(from, from + (room - size).max(Vec2::ZERO));
            let fit = Affine2::from_translation(to)
                * Affine2::from_scale(Vec2::splat(most))
                * Affine2::from_translation(-lo);
            for k in some {
                self.islands[k].at = fit * self.islands[k].at;
            }
        }
    }

    /// The cell nearest to `p`.
    fn cell_of(&self, p: Vec2) -> usize {
        let away = |k: &usize| {
            let [lo, hi] = self.cells[*k];
            p.distance_squared(p.clamp(lo, hi))
        };
        let nearest = (0..self.cells.len()).min_by(|a, b| away(a).total_cmp(&away(b)));
        nearest.unwrap_or(0)
    }

    /// Changes with what [`Arranging::drawn`] gives.
    pub fn state(&self) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        self.selected.hash(&mut h);
        for i in &self.islands {
            i.at.to_cols_array().map(f32::to_bits).hash(&mut h);
        }
        h.finish()
    }

    /// Moves the island at `p` (texture coordinates) by `by`, turns it to the left by `degrees` and
    /// makes it `scale` times as large. False: there is none.
    pub fn move_at(&mut self, ws: &Workspace, p: Vec2, by: Vec2, degrees: f32, scale: f32) -> bool {
        let wide = self.wide();
        let Some(k) = self.island_at(ws, p * wide) else {
            return false;
        };
        self.selected = BTreeSet::from([k]);
        self.change(|about| {
            Affine2::from_translation(about + by * wide)
                * Affine2::from_scale_angle_translation(
                    Vec2::splat(scale),
                    -degrees.to_radians(),
                    Vec2::ZERO,
                )
                * Affine2::from_translation(-about)
        });
        true
    }

    fn remember(&mut self, before: Vec<Affine2>) {
        if before != self.placed() {
            self.before.push(before);
        }
    }

    fn change(&mut self, change: impl Fn(Vec2) -> Affine2) {
        let Some([lo, hi]) = self.bounds(self.selected.iter().copied()) else {
            return;
        };
        let before = self.placed();
        self.lay(&before, change((lo + hi) * 0.5));
        self.remember(before);
    }

    /// Where the grips of the box are: the corners, then the one that turns.
    fn grip_at(&self, p: Vec2, points: f32) -> Option<Grip> {
        let [lo, hi] = self.bounds(self.selected.iter().copied())?;
        let near = |q: Vec2| p.distance(q) < GRAB * points;
        let corners = [lo, Vec2::new(hi.x, lo.y), hi, Vec2::new(lo.x, hi.y)];
        let corner = (0..4).find(|&k| near(corners[k]));
        if let Some(k) = corner {
            return Some(Grip::Size {
                about: corners[(k + 2) % 4],
            });
        }
        let above = Vec2::new((lo.x + hi.x) * 0.5, lo.y - TURN_HANDLE * points);
        near(above).then_some(Grip::Turn {
            about: (lo + hi) * 0.5,
        })
    }

    /// What `grip` does when it is dragged from `from` to `to`.
    fn dragged(grip: Grip, from: Vec2, to: Vec2, steps: bool) -> Affine2 {
        let around = |about: Vec2, change: Affine2| {
            Affine2::from_translation(about) * change * Affine2::from_translation(-about)
        };
        match grip {
            Grip::Move => {
                let by = to - from;
                // (Held to the way it is dragged most.)
                let by = match steps {
                    true if by.x.abs() > by.y.abs() => Vec2::new(by.x, 0.0),
                    true => Vec2::new(0.0, by.y),
                    false => by,
                };
                Affine2::from_translation(by)
            }
            Grip::Size { about } => {
                let along = (from - about).normalize_or(Vec2::X);
                let was = (from - about).length().max(1e-6);
                let scale = ((to - about).dot(along) / was).clamp(0.02, 50.0);
                around(about, Affine2::from_scale(Vec2::splat(scale)))
            }
            Grip::Turn { about } => {
                let angle = (from - about).angle_to(to - about);
                let angle = if angle.is_finite() { angle } else { 0.0 };
                let step = 15f32.to_radians();
                let angle = if steps {
                    (angle / step).round() * step
                } else {
                    angle
                };
                around(about, Affine2::from_angle(angle))
            }
        }
    }

    /// What there is to draw.
    pub fn drawn(&self) -> Arranged {
        let wide = self.wide();
        let mut out = Arranged::default();
        for (k, island) in self.islands.iter().enumerate() {
            let lines = match self.selected.contains(&k) {
                true => &mut out.selected,
                false => &mut out.others,
            };
            let at = |p: Vec2| island.at.transform_point2(p) / wide;
            lines.extend(island.border.iter().map(|e| e.map(at)));
        }
        let bounds = self.bounds(self.selected.iter().copied());
        out.bounds = bounds.map(|b| b.map(|p| p / wide));
        out
    }

    /// The UVs of every triangle that was moved, as the mesh has them (whole numbers counting UDIM
    /// tiles).
    fn corners(&self, ws: &Workspace) -> Vec<(u32, [Vec2; 3])> {
        let wide = self.wide();
        let layout = ws.udim_layout(self.set);
        let mut out = Vec::new();
        for island in self.islands.iter().filter(|i| i.at != Affine2::IDENTITY) {
            let at = |p: Vec2| island.at.transform_point2(p * wide) / wide;
            // The tile its middle is in has all of it.
            let middle = island.at.transform_point2((island.lo + island.hi) * 0.5);
            let cell = self.cell_of(middle);
            let tile = layout.and_then(|l| Some((l.tile_fraction(cell), *l.tiles.get(cell)?)));
            for &t in &island.triangles {
                let corners = ws.surface.triangle_uvs(t).map(at);
                out.push((
                    t,
                    match tile {
                        None => corners,
                        Some(([x, y, w, h], tile)) => corners.map(|p| {
                            let within = (p - Vec2::new(x, y)) / Vec2::new(w, h);
                            within.clamp(Vec2::ZERO, Vec2::ONE)
                                + cadmium_mesh::udim::tile_origin(tile)
                        }),
                    },
                ));
            }
        }
        out
    }
}

impl Workspace {
    /// The marked seams as unwrapping takes them.
    pub(crate) fn seam_sides(&self) -> BTreeMap<usize, BTreeSet<u32>> {
        crate::uvs::seam_sides(&self.scene, &self.project.seams)
    }

    /// Lays triangles of Texture Set `set` elsewhere in its UVs, and carries over what is painted.
    pub(crate) fn lay_by_hand(
        &mut self,
        set: usize,
        corners: &[(u32, [Vec2; 3])],
    ) -> Result<UvReport, String> {
        let uv_set = self.project.mesh.uv_set as usize;
        let mut uvs: MadeUvs = self.project.uvs.as_deref().cloned().unwrap_or_default();
        let mut objects: BTreeMap<usize, Vec<[Vec2; 3]>> = BTreeMap::new();
        for (t, new) in corners {
            let object = self.surface.triangle_object[*t as usize] as usize;
            let all = objects
                .entry(object)
                .or_insert_with(|| crate::uvs::corner_uvs(&self.scene, object, uv_set));
            let mirrored = self.scene.objects[object].world_from_object.determinant() < 0.0;
            let [a, b, c] = *new;
            // (Mirrored objects are turned the right way out: these go back in the file's order.)
            let new = if mirrored { [a, c, b] } else { [a, b, c] };
            all[(t - self.object_start(object)) as usize] = new;
        }
        for (object, corners) in objects {
            let path = self.scene.objects[object].path.clone();
            uvs.objects.retain(|o| o.object != path);
            uvs.objects.push(ObjectUvs {
                object: path,
                corners,
            });
        }
        uvs.objects.sort_by(|a, b| a.object.cmp(&b.object));
        let name = self.project.texture_sets[set].material.clone();
        uvs.materials.entry(name).or_insert(UnwrapSettings {
            seams: Seams::Keep,
            flatten: false,
            ..Default::default()
        });
        self.change_uvs("Move UV islands", Some(uvs))
    }
}

impl Session {
    /// The model's edges, found when they are first asked for.
    pub fn model_edges(&mut self) -> Option<Arc<EdgeGraph>> {
        let ws = self.ws.as_ref()?;
        let key = (self.mesh_generation, ws.surface.uv_revision);
        if let Some((of, edges)) = &self.edges
            && *of == key
        {
            return Some(edges.clone());
        }
        let edges = Arc::new(EdgeGraph::new(&ws.scene, ws.project.mesh.uv_set as usize));
        self.edges = Some((key, edges.clone()));
        Some(edges)
    }

    pub fn marks_seams(&self) -> bool {
        matches!(self.by_hand, Some(ByHand::Seams(_)))
    }

    /// The islands being arranged, if they are.
    pub fn arranging(&self) -> Option<&Arranging> {
        match &self.by_hand {
            Some(ByHand::Islands(a)) => Some(a),
            _ => None,
        }
    }

    fn arranging_mut(&mut self) -> Option<&mut Arranging> {
        match &mut self.by_hand {
            Some(ByHand::Islands(a)) => Some(a),
            _ => None,
        }
    }

    /// Starts or ends marking seams on the model.
    pub fn mark_seams(&mut self, on: bool) {
        self.by_hand = (on && self.ws.is_some()).then(|| ByHand::Seams(SeamTool::default()));
    }

    /// Starts arranging the active Texture Set's islands, or ends it without a change.
    pub fn arrange_islands(&mut self, on: bool) {
        let Some(ws) = &mut self.ws else { return };
        ws.end_stroke();
        let model = (self.mesh_generation, ws.surface.uv_revision);
        let new = || ByHand::Islands(Box::new(Arranging::new(ws, ws.active_set, model)));
        self.by_hand = on.then(new);
    }

    /// Ends what is done by hand where the model or the Texture Set it was of is no longer there.
    pub(crate) fn check_by_hand(&mut self) {
        let Some(ByHand::Islands(a)) = &self.by_hand else {
            return;
        };
        let Some(ws) = &self.ws else { return };
        let other = a.model != (self.mesh_generation, ws.surface.uv_revision)
            || a.set != ws.active_set
            || a.aspect != aspect_of(ws, a.set);
        if other {
            self.by_hand = None;
        }
    }

    /// How many edges are marked.
    pub fn seam_count(&self) -> usize {
        let seams = self.ws.iter().flat_map(|ws| &ws.project.seams);
        seams.map(|s| s.sides.len()).sum()
    }

    fn marked_edges(&self, edges: &EdgeGraph) -> BTreeSet<Edge> {
        let Some(ws) = &self.ws else {
            return BTreeSet::new();
        };
        let sides = ws.seam_sides();
        let each = sides.iter().flat_map(|(o, s)| s.iter().map(|s| (*o, *s)));
        each.filter_map(|(o, s)| edges.marked(o, s)).collect()
    }

    fn set_marked(&mut self, edges: &EdgeGraph, marked: &BTreeSet<Edge>) {
        let Some(ws) = &mut self.ws else { return };
        let mut by: BTreeMap<usize, BTreeSet<u32>> = BTreeMap::new();
        for (object, side) in marked.iter().map(|e| edges.mark(*e)) {
            by.entry(object).or_default().insert(side);
        }
        let mut seams: Vec<ObjectSeams> = by
            .into_iter()
            .map(|(o, sides)| ObjectSeams {
                object: ws.scene.objects[o].path.clone(),
                sides: sides.into_iter().collect(),
            })
            .collect();
        seams.sort_by(|a, b| a.object.cmp(&b.object));
        if seams != ws.project.seams
            && let Err(e) = ws.execute_whatever_is_locked("Mark seams", Command::SetSeams(seams))
        {
            self.notify(Level::Error, e);
        }
    }

    /// Marks seams along all edges that are like that, beside those there are.
    pub fn mark_seams_along(&mut self, which: SeamsAlong) {
        let Some(edges) = self.model_edges() else {
            return;
        };
        let mut marked = self.marked_edges(&edges);
        match which {
            SeamsAlong::Sharp => {
                let from = self.settings.uv.unwrap.crease;
                marked.extend(edges.sharp(from).into_iter().filter(|e| edges.divides(*e)));
            }
            SeamsAlong::Borders => marked.extend(edges.island_borders()),
            SeamsAlong::None => marked.clear(),
        }
        self.set_marked(&edges, &marked);
    }

    /// The edge pointed at while seams are marked.
    fn pointed_edge(&mut self, hit: Option<Hit>) -> Option<Edge> {
        let hit = hit?;
        let edges = self.model_edges()?;
        edges
            .nearest(hit.triangle, hit.barycentric)
            .filter(|e| edges.divides(*e))
    }

    /// Marks the edge at `hit`, or takes its mark away: with `loops` all that goes on from it, with
    /// `way` the shortest way to it from the one before. `to`: marks it, or takes the mark away,
    /// whichever it had.
    pub fn mark_seam_at(&mut self, hit: Hit, way: bool, loops: bool, to: Option<bool>) {
        let Some(edge) = self.pointed_edge(Some(hit)) else {
            return;
        };
        let Some(edges) = self.model_edges() else {
            return;
        };
        let last = match &mut self.by_hand {
            Some(ByHand::Seams(tool)) => tool.last.replace(edge),
            _ => None,
        };
        let mut marked = self.marked_edges(&edges);
        let some = match last.filter(|_| way) {
            Some(last) => edges.path(last, edge),
            None if loops => edges.loop_of(edge),
            None => vec![edge],
        };
        let some = some.into_iter().filter(|e| edges.divides(*e));
        if !to.unwrap_or(way || !marked.contains(&edge)) {
            some.for_each(|e| {
                marked.remove(&e);
            });
        } else {
            marked.extend(some);
        }
        self.set_marked(&edges, &marked);
    }

    /// Changes with what [`Session::seam_lines`] gives.
    pub fn seams_state(&self) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        self.marks_seams().hash(&mut h);
        if let Some(ws) = self.ws.as_ref().filter(|_| self.marks_seams()) {
            for s in &ws.project.seams {
                (&s.object, &s.sides).hash(&mut h);
            }
        }
        h.finish()
    }

    /// Where the marked seams lie in Texture Set `set`: on both of their sides.
    pub fn seam_lines(&mut self, set: usize) -> Vec<[Vec2; 2]> {
        if !self.marks_seams() {
            return Vec::new();
        }
        let Some(edges) = self.model_edges() else {
            return Vec::new();
        };
        let marked = self.marked_edges(&edges);
        let Some(ws) = &self.ws else {
            return Vec::new();
        };
        let material = ws.evaluators[set].material();
        let sides = marked.iter().flat_map(|e| edges.sides(*e));
        sides
            .filter(|(t, _)| ws.surface.triangle_material[*t as usize] == material)
            .map(|(t, k)| {
                let uv = ws.surface.triangle_uvs(t);
                [uv[k], uv[(k + 1) % 3]]
            })
            .collect()
    }

    /// Has the 3D view show the seams while they are marked, and the edge that is pointed at.
    pub fn sync_seams(&mut self) {
        let shown = self.marks_seams().then(|| ShownSeams {
            model: self.mesh_generation,
            seams: self
                .ws
                .as_ref()
                .map_or(Vec::new(), |ws| ws.project.seams.clone()),
            pointed: None,
        });
        let shown = shown.map(|s| ShownSeams {
            pointed: self.pointed_edge(self.hover),
            ..s
        });
        if shown == self.seams_shown || self.ws.is_none() {
            return;
        }
        let mut sides = Vec::new();
        if let (Some(shown), Some(edges)) = (&shown, self.model_edges()) {
            let count = self.ws.as_ref().map_or(0, |ws| ws.surface.triangles.len());
            sides = vec![0u8; count];
            // (Side `k` goes from corner `k` to the next: it is across from the third.)
            let bit = |k: usize| 1u8 << ((k + 2) % 3);
            for (t, k) in self
                .marked_edges(&edges)
                .iter()
                .flat_map(|e| edges.sides(*e))
            {
                sides[t as usize] |= bit(k);
            }
            for (t, k) in shown.pointed.iter().flat_map(|e| edges.sides(*e)) {
                sides[t as usize] |= bit(k) << 3;
            }
        }
        if let Some(r) = &mut self.renderer {
            r.set_lines(&sides);
        }
        self.seams_shown = shown;
    }

    /// Turns the selected islands by quarters, to the left.
    pub fn turn_islands(&mut self, quarters: i32) {
        if let Some(a) = self.arranging_mut() {
            let angle = -std::f32::consts::FRAC_PI_2 * quarters as f32;
            a.change(|about| {
                Affine2::from_translation(about)
                    * Affine2::from_angle(angle)
                    * Affine2::from_translation(-about)
            });
        }
    }

    /// Selects all islands, or none if they are.
    pub fn select_islands(&mut self) {
        if let Some(a) = self.arranging_mut() {
            let all: BTreeSet<usize> = (0..a.islands.len()).collect();
            a.selected = if a.selected == all {
                BTreeSet::new()
            } else {
                all
            };
        }
    }

    /// Takes the last change of the islands back; false when there is none.
    pub(crate) fn undo_arranging(&mut self) -> bool {
        let Some(a) = self.arranging_mut() else {
            return false;
        };
        let Some(before) = a.before.pop() else {
            return false;
        };
        a.islands
            .iter_mut()
            .zip(before)
            .for_each(|(i, at)| i.at = at);
        true
    }

    /// Escape and Enter while something is done by hand. False: they mean something else.
    pub fn by_hand_key(&mut self, enter: bool) -> bool {
        match (&self.by_hand, enter) {
            (None, _) => return false,
            (Some(ByHand::Islands(_)), true) => self.apply_islands(),
            _ => self.by_hand = None,
        }
        true
    }

    /// What the mouse does while something is done by hand, in the 2D view (`flat`) or the 3D view.
    pub fn by_hand_hint(&self, flat: bool) -> Option<&'static str> {
        Some(match (self.by_hand.as_ref()?, flat) {
            (ByHand::Seams(_), _) => {
                "Click: mark or unmark  \u{b7}  Shift+click: path from the last one  \u{b7}  Ctrl+click: along the edge"
            }
            (ByHand::Islands(_), true) => {
                "Drag: move  \u{b7}  Corners: scale  \u{b7}  Handle: rotate  \u{b7}  Shift: snap  \u{b7}  Enter: apply  \u{b7}  Esc: cancel"
            }
            (ByHand::Islands(_), false) => "Move the islands in the 2D view",
        })
    }

    /// Lays the islands out as they were arranged. One step to undo.
    pub fn apply_islands(&mut self) {
        let Some(a) = self.arranging().filter(|a| a.changed()) else {
            self.by_hand = None;
            return;
        };
        let Some(ws) = &self.ws else { return };
        if self.busy() {
            return;
        }
        let (set, corners) = (a.set, a.corners(ws));
        self.by_hand = None;
        self.change_uvs("Moving the UV islands", None, move |ws| {
            let report = ws.lay_by_hand(set, &corners)?;
            Ok(("Moved the UV islands".into(), report))
        });
    }

    /// The pointer over the 2D view while islands are arranged there.
    pub(crate) fn arrange_input(&mut self, f: &PointerFrame) {
        let view = self.uv.image;
        let to_uv = |p: Vec2| (p - view.min) / view.size().max(Vec2::splat(1e-6));
        let Some(ByHand::Islands(a)) = &mut self.by_hand else {
            return;
        };
        let Some(ws) = &self.ws else { return };
        let points = 1.0 / view.width().max(1e-6);
        let place = |a: &Arranging, p: Vec2| to_uv(p) * a.wide();
        let steps = f.modifiers.shift;
        if let Some(p) = f
            .hover
            .filter(|_| f.pressed(Button::Primary) && !f.modifiers.alt)
        {
            let p = place(a, p);
            let mut grip = a.grip_at(p, points);
            if grip.is_none() {
                let more = f.modifiers.shift || f.modifiers.command;
                match a.island_at(ws, p) {
                    Some(k) => {
                        if more && a.selected.contains(&k) {
                            a.selected.remove(&k);
                        } else {
                            if !more && !a.selected.contains(&k) {
                                a.selected.clear();
                            }
                            a.selected.insert(k);
                            grip = Some(Grip::Move);
                        }
                    }
                    None if !more => a.selected.clear(),
                    None => {}
                }
            }
            a.drag = grip.map(|grip| Drag {
                grip,
                from: p,
                before: a.placed(),
            });
        }
        if let Some(drag) = a.drag.take() {
            if let Some(&to) = f.moves.last() {
                let to = place(a, to);
                // (A click that trembles moves nothing.)
                let far = to.distance(drag.from) > 3.0 * points || a.placed() != drag.before;
                if far {
                    a.lay(
                        &drag.before,
                        Arranging::dragged(drag.grip, drag.from, to, steps),
                    );
                }
            }
            if f.released(Button::Primary) || !f.down(Button::Primary) {
                a.remember(drag.before);
            } else {
                a.drag = Some(drag);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::session::PendingAction;
    use cadmium_material::Channel;
    use glam::Vec3;

    fn session(mesh: &str) -> Session {
        let waker = Arc::new(|| {});
        let mut s = Session::new(None, String::new(), Default::default(), waker);
        s.settings.new_resolution = 128;
        s.perform(PendingAction::Open(mesh.into()));
        s.wait_for_job();
        s
    }

    fn at(s: &Session, from: Vec3) -> Hit {
        let ws = s.ws.as_ref().expect("open");
        ws.pick(from, -from.normalize()).expect("on the model")
    }

    #[test]
    fn seams_are_marked_and_unwrapped_along() {
        let mut s = session("fixture:cube");
        s.mark_seams(true);
        // Near an upright edge of the cube, from the front.
        let near = Vec3::new(1.96, 0.1, 2.0);
        let hit = at(&s, near);
        s.mark_seam_at(hit, false, true, None);
        let marked = s.seam_count();
        assert!(marked >= 1);
        let ws = s.ws.as_ref().expect("open");
        assert_eq!(ws.history.undo_label(), Some("Mark seams"));
        assert!(!s.seam_lines(0).is_empty());
        // The same again takes them away; undone, they are there again.
        s.mark_seam_at(hit, false, true, None);
        assert_eq!(s.seam_count(), 0);
        s.undo(false);
        assert_eq!(s.seam_count(), marked);
        // All sharp edges, and unwrapped with them alone: six squares over both Texture Sets.
        s.mark_seams_along(SeamsAlong::Sharp);
        s.settings.uv.unwrap.seams = Seams::Marked;
        let settings = s.settings.uv.unwrap;
        s.unwrap(vec![0, 1], settings);
        s.wait_for_job();
        s.measured_layout().expect("measured");
        let islands: u32 = s
            .layout_info()
            .expect("there")
            .stats
            .values()
            .map(|i| i.islands)
            .sum();
        assert_eq!(islands, 6);
        // They are kept with the project.
        let dir = tempfile::tempdir().expect("dir");
        let path = dir.path().join("seams.cdproj");
        let count = s.seam_count();
        s.save_to(path.clone(), None);
        s.wait_for_job();
        s.perform(PendingAction::Open(path.display().to_string()));
        s.wait_for_job();
        assert_eq!(s.seam_count(), count);
        s.mark_seams_along(SeamsAlong::None);
        assert_eq!(s.seam_count(), 0);
    }

    #[test]
    fn islands_are_moved_with_what_is_painted_on_them() {
        let mut s = session("fixture:cube");
        let front = at(&s, Vec3::new(0.0, 0.0, 3.0));
        let ws = s.ws.as_mut().expect("open");
        let set = front.set.expect("of a set");
        ws.active_set = set;
        let layer = ws.project.texture_sets[set].layers[0].id;
        ws.active_layer = Some(layer);
        let brush = cadmium_painting::BrushParams {
            radius: 0.3,
            hardness: 1.0,
            ..Default::default()
        };
        let red =
            cadmium_painting::ChannelValues::from([(Channel::BaseColor, [1.0, 0.0, 0.0, 1.0])]);
        let spec = crate::tools::StrokeSpec::new(cadmium_painting::Tool::Paint, brush, red, 1.0);
        ws.begin_stroke_with(&front, spec).expect("begins");
        ws.end_stroke();
        let seen = |s: &Session| {
            let ws = s.ws.as_ref().expect("open");
            let hit = at(s, Vec3::new(0.0, 0.0, 3.0));
            let ev = &ws.evaluators[set];
            let (_, x, y) = ws.hit_texel(&hit).expect("a texel");
            let px = ev.composite(&ws.project.texture_sets[set], Channel::BaseColor);
            (
                ws.surface.interpolate_uv(hit.triangle, hit.barycentric),
                px[(y * ev.map().width() + x) as usize],
            )
        };
        let (uv, color) = seen(&s);
        assert!(color.x > 0.8 && color.y < 0.1, "{color}");

        s.uv.layout(
            crate::geometry::Rect::from_min_size(Vec2::ZERO, Vec2::splat(500.0)),
            (128, 128),
        );
        s.arrange_islands(true);
        let screen = |s: &Session, uv: Vec2| s.uv.uv_to_screen(uv);
        let frame = |at: Vec2, down: bool, pressed: bool| PointerFrame {
            hover: Some(at),
            moves: vec![at],
            pressed: [pressed, false, false],
            released: [!down, false, false],
            down: [down, false, false],
            ..Default::default()
        };
        // Taken in the middle and dragged: it goes along, and stays in the texture.
        let from = screen(&s, uv);
        s.arrange_input(&frame(from, true, true));
        assert_eq!(s.arranging().expect("on").selected.len(), 1);
        s.arrange_input(&frame(from + Vec2::new(30.0, 40.0), true, false));
        s.arrange_input(&frame(from + Vec2::new(4000.0, 40.0), false, false));
        let [lo, hi] = s.arranging().expect("on").drawn().bounds.expect("a box");
        assert!((hi.x - 1.0).abs() < 1e-5 && lo.x > 0.0);
        // Taken back, and turned a quarter.
        s.undo(false);
        assert!(!s.arranging().expect("on").changed());
        s.turn_islands(1);
        let turned = s.arranging().expect("on").drawn().bounds.expect("a box");
        assert!(turned[0].is_finite() && s.arranging().expect("on").changed());
        s.apply_islands();
        s.wait_for_job();
        assert!(s.arranging().is_none());
        let ws = s.ws.as_ref().expect("open");
        assert_eq!(ws.history.undo_label(), Some("Move UV islands"));
        assert!(ws.has_made_uvs(set));
        let (_, color) = seen(&s);
        assert!(
            color.x > 0.8 && color.y < 0.1,
            "it is painted there still: {color}"
        );
        s.undo(false);
        s.wait_for_job();
        assert!((seen(&s).0 - uv).length() < 1e-5);
    }

    #[test]
    fn grips_size_and_turn_about_the_right_places() {
        let about = Vec2::new(0.2, 0.2);
        let size = Arranging::dragged(
            Grip::Size { about },
            Vec2::splat(0.4),
            Vec2::splat(0.6),
            false,
        );
        assert!((size.transform_point2(about) - about).length() < 1e-6);
        assert!((size.transform_point2(Vec2::splat(0.4)) - Vec2::splat(0.6)).length() < 1e-6);
        let turn = Arranging::dragged(
            Grip::Turn { about },
            about + Vec2::X,
            about + Vec2::new(1.0, 0.9),
            true,
        );
        let to = turn.transform_point2(about + Vec2::X) - about;
        assert!((to.to_angle().to_degrees() - 45.0).abs() < 1e-3);
        let slide = Arranging::dragged(Grip::Move, Vec2::ZERO, Vec2::new(0.3, 0.1), true);
        assert_eq!(slide.transform_point2(Vec2::ZERO), Vec2::new(0.3, 0.0));
    }
}
