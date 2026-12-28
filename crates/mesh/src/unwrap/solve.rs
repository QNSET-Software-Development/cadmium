//! A direct solver for the sparse symmetric positive definite systems flattening leads to: an
//! up-looking Cholesky factorization in a nested dissection order.
//!
//! An island's system is factored once and solved many times. The order comes from where the
//! vertices are: a surface cut in half again and again fills in little.

use glam::DVec3;

/// A symmetric matrix being put together: its lower triangle, entries in one place added up.
#[derive(Debug, Default, Clone)]
pub struct Symmetric {
    n: usize,
    entries: Vec<(u32, u32, f64)>,
}

impl Symmetric {
    pub fn new(n: usize) -> Self {
        Symmetric {
            n,
            entries: Vec::new(),
        }
    }

    /// Adds `v` at `(i, j)` and `(j, i)`.
    pub fn add(&mut self, i: usize, j: usize, v: f64) {
        let (i, j) = if i >= j { (i, j) } else { (j, i) };
        self.entries.push((i as u32, j as u32, v));
    }
}

/// `L L^T`, of a matrix whose rows were put in another order.
#[derive(Debug)]
pub struct Cholesky {
    /// The old number of each new row.
    order: Vec<u32>,
    starts: Vec<usize>,
    rows: Vec<u32>,
    values: Vec<f64>,
}

const NONE: u32 = u32::MAX;

/// Orders vertices at `places`, joined by `edges`, so that a matrix with those edges as its entries
/// fills in little: each half of the surface before the line between them.
pub fn dissect(places: &[DVec3], edges: &[(u32, u32)]) -> Vec<u32> {
    const LEAF: usize = 24;
    let n = places.len();
    let mut starts = vec![0usize; n + 1];
    for &(a, b) in edges {
        starts[a as usize + 1] += 1;
        starts[b as usize + 1] += 1;
    }
    for i in 0..n {
        starts[i + 1] += starts[i];
    }
    let mut next = starts.clone();
    let mut beside = vec![0u32; starts[n]];
    for &(a, b) in edges {
        beside[next[a as usize]] = b;
        next[a as usize] += 1;
        beside[next[b as usize]] = a;
        next[b as usize] += 1;
    }
    let mut nodes: Vec<u32> = (0..n as u32).collect();
    // Which part each vertex is in now: the parts are numbered as they are made.
    let mut part = vec![0u32; n];
    let mut parts = 1u32;
    // Ranges of `nodes`, still to be put in order in place: what is last in a range stays last.
    let mut open = vec![(0usize, n)];
    while let Some((from, to)) = open.pop() {
        if to - from <= LEAF {
            continue;
        }
        let some = &mut nodes[from..to];
        let (mut lo, mut hi) = (DVec3::INFINITY, DVec3::NEG_INFINITY);
        for &i in some.iter() {
            lo = lo.min(places[i as usize]);
            hi = hi.max(places[i as usize]);
        }
        let size = hi - lo;
        let axis = if size.x >= size.y && size.x >= size.z {
            0
        } else if size.y >= size.z {
            1
        } else {
            2
        };
        let half = some.len() / 2;
        some.select_nth_unstable_by(half, |a, b| {
            places[*a as usize][axis]
                .total_cmp(&places[*b as usize][axis])
                .then(a.cmp(b))
        });
        let (left, right) = (parts, parts + 1);
        parts += 2;
        for (k, &i) in some.iter().enumerate() {
            part[i as usize] = if k < half { left } else { right };
        }
        // Between the halves: the vertices of the left one with a neighbour in the right one.
        let touches = |i: u32| {
            beside[starts[i as usize]..starts[i as usize + 1]]
                .iter()
                .any(|&j| part[j as usize] == right)
        };
        let (mut inner, mut between) = (Vec::new(), Vec::new());
        for &i in &some[..half] {
            if touches(i) {
                between.push(i);
            } else {
                inner.push(i);
            }
        }
        let (a, b) = (inner.len(), some.len() - between.len());
        let ordered: Vec<u32> = inner
            .into_iter()
            .chain(some[half..].iter().copied())
            .chain(between.iter().copied())
            .collect();
        some.copy_from_slice(&ordered);
        for i in between {
            part[i as usize] = 0;
        }
        open.push((from, from + a));
        open.push((from + a, from + b));
    }
    nodes
}

/// `order` with every entry `i` replaced by `2 i` and `2 i + 1`: for systems with both
/// coordinates of a vertex among the unknowns.
pub fn doubled(order: &[u32]) -> Vec<u32> {
    order.iter().flat_map(|&i| [2 * i, 2 * i + 1]).collect()
}

impl Cholesky {
    /// Factors `a` with its rows in `order`. `None` when it is not positive definite.
    pub fn new(a: &Symmetric, order: Vec<u32>) -> Option<Cholesky> {
        let n = a.n;
        debug_assert_eq!(order.len(), n);
        let mut place = vec![0u32; n];
        for (new, &old) in order.iter().enumerate() {
            place[old as usize] = new as u32;
        }
        // The upper triangle by columns, entries in one place added up.
        let mut starts = vec![0usize; n + 1];
        let moved = |&(i, j, v): &(u32, u32, f64)| {
            let (i, j) = (place[i as usize], place[j as usize]);
            (i.min(j), i.max(j), v)
        };
        for e in &a.entries {
            starts[moved(e).1 as usize + 1] += 1;
        }
        for i in 0..n {
            starts[i + 1] += starts[i];
        }
        let mut next = starts.clone();
        let mut column = vec![(0u32, 0f64); a.entries.len()];
        for e in &a.entries {
            let (row, col, v) = moved(e);
            column[next[col as usize]] = (row, v);
            next[col as usize] += 1;
        }
        // The elimination tree, and how many entries each column of the factor has.
        let mut parent = vec![NONE; n];
        let mut ancestor = vec![NONE; n];
        let mut mark = vec![NONE; n];
        let mut counts = vec![1usize; n];
        for k in 0..n {
            for &(i, _) in &column[starts[k]..starts[k + 1]] {
                let mut i = i;
                while i != NONE && (i as usize) < k {
                    let up = ancestor[i as usize];
                    ancestor[i as usize] = k as u32;
                    if up == NONE {
                        parent[i as usize] = k as u32;
                    }
                    i = up;
                }
            }
        }
        for k in 0..n {
            mark[k] = k as u32;
            for &(i, _) in &column[starts[k]..starts[k + 1]] {
                let mut i = i;
                while mark[i as usize] != k as u32 {
                    mark[i as usize] = k as u32;
                    counts[i as usize] += 1;
                    i = parent[i as usize];
                }
            }
        }
        let mut heads = vec![0usize; n + 1];
        for i in 0..n {
            heads[i + 1] = heads[i] + counts[i];
        }
        let mut rows = vec![0u32; heads[n]];
        let mut values = vec![0f64; heads[n]];
        let mut fill = heads.clone();
        let mut x = vec![0f64; n];
        let mut pattern: Vec<u32> = Vec::new();
        let mut path: Vec<u32> = Vec::new();
        mark.fill(NONE);
        for k in 0..n {
            // The pattern of row k: up the tree from each entry of column k.
            pattern.clear();
            mark[k] = k as u32;
            let mut d = 0.0;
            for &(i, v) in &column[starts[k]..starts[k + 1]] {
                if i as usize == k {
                    d += v;
                    continue;
                }
                x[i as usize] += v;
                path.clear();
                let mut i = i;
                while mark[i as usize] != k as u32 {
                    mark[i as usize] = k as u32;
                    path.push(i);
                    i = parent[i as usize];
                }
                pattern.extend(path.iter().rev());
            }
            // (Each path was pushed from its top down, later ones are below earlier ones: read
            // backwards, a column comes before all it adds to.)
            for &i in pattern.iter().rev() {
                let i = i as usize;
                let from = heads[i];
                let l = x[i] / values[from];
                x[i] = 0.0;
                for p in from + 1..fill[i] {
                    x[rows[p] as usize] -= values[p] * l;
                }
                d -= l * l;
                rows[fill[i]] = k as u32;
                values[fill[i]] = l;
                fill[i] += 1;
            }
            if d <= 0.0 || !d.is_finite() {
                return None;
            }
            rows[fill[k]] = k as u32;
            values[fill[k]] = d.sqrt();
            fill[k] += 1;
        }
        Some(Cholesky {
            order,
            starts: heads,
            rows,
            values,
        })
    }

    /// The `x` with `A x = b`.
    pub fn solve(&self, b: &[f64]) -> Vec<f64> {
        let n = self.order.len();
        let mut y: Vec<f64> = self.order.iter().map(|&i| b[i as usize]).collect();
        for k in 0..n {
            let (from, to) = (self.starts[k], self.starts[k + 1]);
            let v = y[k] / self.values[from];
            y[k] = v;
            for p in from + 1..to {
                y[self.rows[p] as usize] -= self.values[p] * v;
            }
        }
        for k in (0..n).rev() {
            let (from, to) = (self.starts[k], self.starts[k + 1]);
            let mut v = y[k];
            for p in from + 1..to {
                v -= self.values[p] * y[self.rows[p] as usize];
            }
            y[k] = v / self.values[from];
        }
        let mut x = vec![0.0; n];
        for (k, &i) in self.order.iter().enumerate() {
            x[i as usize] = y[k];
        }
        x
    }

    /// Entries of the factor.
    #[cfg(test)]
    fn len(&self) -> usize {
        self.values.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A sheet of `w` * `h` points, each joined to its neighbours, held at one corner.
    fn sheet(w: usize, h: usize) -> (Symmetric, Vec<DVec3>, Vec<(u32, u32)>) {
        let mut a = Symmetric::new(w * h);
        let at = |x: usize, y: usize| y * w + x;
        let mut edges = Vec::new();
        let places = (0..w * h)
            .map(|i| DVec3::new((i % w) as f64, (i / w) as f64, 0.0))
            .collect();
        for y in 0..h {
            for x in 0..w {
                for (p, q) in [(x + 1, y), (x, y + 1), (x + 1, y + 1)] {
                    if p < w && q < h {
                        let (i, j) = (at(x, y), at(p, q));
                        let v = 1.0 + ((i * 7 + j) % 5) as f64;
                        a.add(i, i, v);
                        a.add(j, j, v);
                        a.add(i, j, -v);
                        edges.push((i as u32, j as u32));
                    }
                }
            }
        }
        a.add(0, 0, 1.0);
        (a, places, edges)
    }

    #[test]
    fn systems_are_solved_and_fill_in_little() {
        let (a, places, edges) = sheet(60, 45);
        let order = dissect(&places, &edges);
        let mut seen = order.clone();
        seen.sort_unstable();
        assert!(seen.iter().enumerate().all(|(i, &o)| i as u32 == o));
        let wanted: Vec<f64> = (0..a.n).map(|i| ((i * 37) % 11) as f64 - 5.0).collect();
        let mut b = vec![0.0; a.n];
        for &(i, j, v) in &a.entries {
            b[i as usize] += v * wanted[j as usize];
            if i != j {
                b[j as usize] += v * wanted[i as usize];
            }
        }
        let f = Cholesky::new(&a, order).expect("positive definite");
        let x = f.solve(&b);
        for (x, w) in x.iter().zip(&wanted) {
            assert!((x - w).abs() < 1e-6, "{x} for {w}");
        }
        let plain = Cholesky::new(&a, (0..a.n as u32).collect()).expect("factored");
        assert!(f.len() * 2 < plain.len(), "{} of {}", f.len(), plain.len());
    }

    #[test]
    fn what_is_not_positive_definite_is_refused() {
        let mut a = Symmetric::new(2);
        a.add(0, 0, 1.0);
        a.add(1, 1, 1.0);
        a.add(0, 1, 2.0);
        assert!(Cholesky::new(&a, vec![0, 1]).is_none());
        assert_eq!(doubled(&[2, 0, 1]), [4, 5, 0, 1, 2, 3]);
    }
}
