//! Laying a graph's nodes out for the editor: what gives to the left of what takes.

use crate::{Graph, Input, NodeId};
use std::collections::HashMap;

/// Room between nodes.
const GAP: [f32; 2] = [60.0, 24.0];

impl Graph {
    /// Lays all nodes out in columns, each to the left of those it feeds. `size` is how large a
    /// node is drawn.
    pub fn arrange(&mut self, size: &dyn Fn(&crate::Node) -> [f32; 2]) {
        // How many wires away from an end each node is, at most.
        let mut depth: HashMap<NodeId, usize> = self.nodes.iter().map(|n| (n.id, 0)).collect();
        for _ in 0..self.nodes.len() {
            let mut moved = false;
            for n in &self.nodes {
                let d = depth[&n.id];
                for i in n.inputs.values() {
                    if let Input::Link { node, .. } = i
                        && let Some(at) = depth.get_mut(node)
                        && *at < d + 1
                        && d < self.nodes.len()
                    {
                        *at = d + 1;
                        moved = true;
                    }
                }
            }
            if !moved {
                break;
            }
        }
        let columns = depth.values().max().map_or(0, |d| d + 1);
        // From the outputs leftwards: a node goes next to the middle of those it feeds.
        let mut x = 0.0;
        let mut middle: HashMap<NodeId, f32> = HashMap::new();
        for column in 0..columns {
            let mut here: Vec<(f32, usize)> = Vec::new();
            let mut wide = 0f32;
            for (k, n) in self.nodes.iter().enumerate() {
                if depth[&n.id] != column {
                    continue;
                }
                let mut fed = Vec::new();
                for m in &self.nodes {
                    let specs = m.inputs.values().enumerate();
                    for (slot, i) in specs {
                        if matches!(i, Input::Link { node, .. } if *node == n.id)
                            && let Some(y) = middle.get(&m.id)
                        {
                            fed.push(y + slot as f32);
                        }
                    }
                }
                let at = if fed.is_empty() {
                    k as f32 * 1000.0 * f32::from(u8::from(column == 0))
                } else {
                    fed.iter().sum::<f32>() / fed.len() as f32
                };
                here.push((at, k));
                wide = wide.max(size(n)[0]);
            }
            here.sort_by(|a, b| a.0.total_cmp(&b.0));
            let tall: f32 = here
                .iter()
                .map(|(_, k)| size(&self.nodes[*k])[1] + GAP[1])
                .sum();
            let around = if column == 0 {
                0.0
            } else {
                here.iter().map(|(y, _)| *y).sum::<f32>() / here.len().max(1) as f32
            };
            let mut y = around - tall * 0.5;
            x -= wide + GAP[0];
            for (_, k) in here {
                let h = size(&self.nodes[k])[1];
                self.nodes[k].at = [x, y];
                middle.insert(self.nodes[k].id, y + h * 0.5);
                y += h + GAP[1];
            }
        }
        // The upper left corner is at the origin.
        let low = self
            .nodes
            .iter()
            .fold([f32::MAX; 2], |a, n| [a[0].min(n.at[0]), a[1].min(n.at[1])]);
        for n in &mut self.nodes {
            n.at = [(n.at[0] - low[0]).round(), (n.at[1] - low[1]).round()];
        }
    }

    /// About how large a node is drawn, for graphs laid out before anything draws them.
    pub fn usual_size(&self, graphs: &[Graph]) -> impl Fn(&crate::Node) -> [f32; 2] + use<> {
        let heights: HashMap<NodeId, f32> = self
            .nodes
            .iter()
            .map(|n| {
                let rows = n.kind.inputs(graphs).len() + n.kind.outputs(self, graphs).len();
                (n.id, 34.0 + rows as f32 * 20.0 + 72.0)
            })
            .collect();
        move |n| [170.0, heights.get(&n.id).copied().unwrap_or(120.0)]
    }
}
