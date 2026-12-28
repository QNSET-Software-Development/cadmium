//! Pictures of what each node of a graph gives, for the graph editor: one repeat of the pattern on a
//! tile with worn edges, computed on the processor, on a thread of its own.

use crate::session::Waker;
use cadmium_graph::{Flat, Graph, NodeId, Prepared, Program, Setting, SocketKind};
use cadmium_material::color::linear_to_srgb;
use cadmium_painting::{ImageLibrary, TextureContext, TexturePlacement, TexturePoint};
use cadmium_procedural::SurfacePoint;
use glam::{Vec2, Vec3, Vec4};
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Condvar, Mutex};

/// Pixels a side of a node's picture.
pub const SIDE: u32 = 96;

/// What the pictures are of.
#[derive(Debug, Clone)]
pub struct Request {
    pub graph: Graph,
    /// Those a graph used as a node is found in.
    pub graphs: Vec<Graph>,
    /// What its parameters are (those not in it: their defaults).
    pub values: BTreeMap<String, [f32; 3]>,
    pub seed: u32,
    pub images: Arc<ImageLibrary>,
}

/// A picture for each node: rows of RGB, [`SIDE`] pixels a side.
pub type Pictures = HashMap<NodeId, Vec<u8>>;

/// The tile the pictures show, as the mesh maps would describe it: a flat panel, its edges worn,
/// with a groove round it, seen from the front.
fn panel(uv: Vec2) -> SurfacePoint {
    let edge = uv.min(Vec2::ONE - uv).min_element();
    let hollow = (1.0 - (edge - 0.16).abs() / 0.05).max(0.0);
    let ridge = (1.0 - edge / 0.09).max(0.0);
    let column = ((uv.x * 3.0) as i32 + 3 * ((uv.y * 3.0) as i32)) as f32;
    SurfacePoint {
        position: Vec3::new(uv.x - 0.5, uv.y - 0.5, 0.0),
        // (Turned a little further up towards the top.)
        normal: Vec3::new(0.0, uv.y * 2.0 - 1.0, 1.0).normalize(),
        ao: 1.0 - 0.45 * hollow,
        curvature: 0.5 + 0.5 * ridge - 0.4 * hollow,
        thickness: (0.3 + edge * 1.4).min(1.0),
        id: Vec3::new(
            (column * 0.37).fract(),
            (column * 0.61).fract(),
            (column * 0.83).fract(),
        ),
    }
}

/// What lies below, for graphs that read it: colours from side to side with a disc in the middle.
fn below(uv: Vec2) -> Vec4 {
    let disc = ((0.33 - (uv - Vec2::splat(0.5)).length()) * 40.0).clamp(0.0, 1.0);
    let side = Vec3::new(0.75, 0.16, 0.08).lerp(Vec3::new(0.05, 0.25, 0.6), uv.x);
    let middle = Vec3::new(0.9, 0.6, 0.12) * (0.4 + 0.6 * uv.y);
    side.lerp(middle, disc).extend(1.0)
}

/// Computes the pictures.
pub fn pictures(request: &Request, side: u32) -> Pictures {
    let value = |p: &cadmium_graph::Param| {
        let set = request.values.get(&p.key);
        set.copied().unwrap_or(p.default)
    };
    let (flat, found) = Flat::every(&request.graph, &request.graphs, &value, request.seed);
    // The first output of each node.
    let mut wanted = Vec::new();
    for ((node, _), input) in found {
        if wanted.iter().all(|(n, _, _)| *n != node) {
            wanted.push((node, input, flat.kind(&input)));
        }
    }
    let ctx = TextureContext {
        bounds_min: Vec3::splat(-0.5),
        bounds_max: Vec3::splat(0.5),
        tile: [side; 2],
        texel_world: 1.0 / side as f32,
    };
    let setting = Setting {
        ctx: &ctx,
        images: &request.images,
    };
    let mut out = Pictures::new();
    let mut open: Vec<Vec<_>> = wanted.chunks(16).map(<[_]>::to_vec).collect();
    while let Some(some) = open.pop() {
        let targets: Vec<_> = some.iter().map(|(_, i, k)| (None, *i, *k)).collect();
        let program = match Program::giving(&flat, &targets) {
            Ok(p) => p,
            // (Too much for one program: in halves.)
            Err(_) if some.len() > 1 => {
                let (a, b) = some.split_at(some.len() / 2);
                open.extend([a.to_vec(), b.to_vec()]);
                continue;
            }
            Err(_) => continue,
        };
        let graph = Prepared::new(program, &TexturePlacement::default(), setting);
        let rows: Vec<Vec<Vec4>> = rows(&graph, side);
        for (k, (node, _, kind)) in some.iter().enumerate() {
            let mut px = Vec::with_capacity((side * side * 3) as usize);
            for v in rows.iter().flat_map(|r| r.chunks_exact(some.len())) {
                let v = v[k].truncate();
                let c = match kind {
                    SocketKind::Value => v,
                    SocketKind::Color => {
                        Vec3::from(v.max(Vec3::ZERO).to_array().map(linear_to_srgb))
                    }
                    SocketKind::Position => (v - v.floor()) * Vec3::new(1.0, 1.0, 0.0),
                };
                px.extend(
                    c.to_array()
                        .map(|c| (c.clamp(0.0, 1.0) * 255.0 + 0.5) as u8),
                );
            }
            out.insert(*node, px);
        }
    }
    out
}

/// What the program gives at every pixel, row by row from the top, on a few threads.
fn rows(graph: &Prepared, side: u32) -> Vec<Vec<Vec4>> {
    let row = |y: u32| {
        let mut out = Vec::new();
        let mut all = Vec::new();
        for x in 0..side {
            let uv = Vec2::new(x as f32 + 0.5, (side - y) as f32 - 0.5) / side as f32;
            let s = panel(uv);
            let at = TexturePoint {
                valid: true,
                uv,
                position: s.position,
                normal: s.normal,
                tangent: Vec4::new(1.0, 0.0, 0.0, 1.0),
            };
            let under = vec![below(uv); graph.program.below.len()];
            graph.run(&at, &s, &under, &mut out);
            all.extend_from_slice(&out);
        }
        all
    };
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(4)) as u32;
    let row = &row;
    std::thread::scope(|scope| {
        let jobs: Vec<_> = (0..threads)
            .map(|t| {
                scope.spawn(move || {
                    (t..side)
                        .step_by(threads as usize)
                        .map(|y| (y, row(y)))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        let mut all: Vec<_> = jobs
            .into_iter()
            .flat_map(|j| j.join().unwrap_or_default())
            .collect();
        all.sort_by_key(|(y, _)| *y);
        all.into_iter().map(|(_, r)| r).collect()
    })
}

#[derive(Debug, Default)]
struct Desk {
    /// The newest request, and its number.
    asked: Option<(u64, Request)>,
    done: Option<(u64, Pictures)>,
    closed: bool,
}

/// Makes pictures in the background: of the newest request only.
#[derive(Debug)]
pub struct Painter {
    desk: Arc<(Mutex<Desk>, Condvar)>,
    number: u64,
}

impl Painter {
    /// `waker` is called when pictures are ready.
    pub fn new(waker: Option<Waker>) -> Painter {
        let desk = Arc::<(Mutex<Desk>, Condvar)>::default();
        let theirs = desk.clone();
        std::thread::spawn(move || {
            let (desk, called) = &*theirs;
            loop {
                let (number, request) = {
                    let mut d = desk.lock().unwrap_or_else(|e| e.into_inner());
                    loop {
                        if d.closed {
                            return;
                        }
                        if let Some(next) = d.asked.take() {
                            break next;
                        }
                        d = called.wait(d).unwrap_or_else(|e| e.into_inner());
                    }
                };
                let made = pictures(&request, SIDE);
                let mut d = desk.lock().unwrap_or_else(|e| e.into_inner());
                d.done = Some((number, made));
                drop(d);
                if let Some(w) = &waker {
                    w();
                }
            }
        });
        Painter { desk, number: 0 }
    }

    /// Asks for the pictures of `request`, instead of any asked for before; returns its number.
    pub fn ask(&mut self, request: Request) -> u64 {
        self.number += 1;
        let (desk, called) = &*self.desk;
        let mut d = desk.lock().unwrap_or_else(|e| e.into_inner());
        d.asked = Some((self.number, request));
        called.notify_one();
        self.number
    }

    /// The newest pictures that are ready and were not taken yet, with the number of their request.
    pub fn take(&mut self) -> Option<(u64, Pictures)> {
        let mut d = self.desk.0.lock().unwrap_or_else(|e| e.into_inner());
        d.done.take()
    }
}

impl Drop for Painter {
    fn drop(&mut self) {
        let (desk, called) = &*self.desk;
        desk.lock().unwrap_or_else(|e| e.into_inner()).closed = true;
        called.notify_one();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(graph: &Graph) -> Request {
        Request {
            graph: graph.clone(),
            graphs: Vec::new(),
            values: BTreeMap::new(),
            seed: 0,
            images: Default::default(),
        }
    }

    #[test]
    fn every_node_of_the_ready_made_graphs_has_a_picture() {
        for p in crate::graphs::presets() {
            let made = pictures(&request(&p.graph), 24);
            for n in &p.graph.nodes {
                let px = made
                    .get(&n.id)
                    .unwrap_or_else(|| panic!("{}: no picture of node {}", p.graph.name, n.id.0));
                assert_eq!(px.len(), 24 * 24 * 3);
            }
        }
        // They show something: bricks have two colours at least.
        let bricks = crate::graphs::preset("brick wall").expect("in the library");
        let made = pictures(&request(bricks), SIDE);
        let end = bricks
            .nodes
            .iter()
            .find(|n| {
                matches!(n.kind, cadmium_graph::NodeKind::Output { channel: Some(c) }
                    if c == cadmium_material::Channel::BaseColor)
            })
            .expect("its colour");
        let px = &made[&end.id];
        let reds: Vec<u8> = px.chunks(3).map(|c| c[0]).collect();
        let (lo, hi) = (reds.iter().min(), reds.iter().max());
        assert!(hi.expect("some") - lo.expect("some") > 40);
    }

    #[test]
    fn the_newest_request_is_answered() {
        let mut painter = Painter::new(None);
        let graph = &crate::graphs::presets()[0].graph;
        let mut last = 0;
        for _ in 0..5 {
            last = painter.ask(request(graph));
        }
        let start = std::time::Instant::now();
        loop {
            if let Some((number, made)) = painter.take()
                && number == last
            {
                assert_eq!(made.len(), graph.nodes.len());
                break;
            }
            assert!(start.elapsed().as_secs() < 60, "no pictures");
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }
}
