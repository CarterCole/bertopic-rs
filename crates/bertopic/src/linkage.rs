//! Average-linkage agglomerative clustering on a precomputed distance matrix, cut to
//! `k` clusters: the merge rule of `AgglomerativeClustering(linkage="average")` that
//! BERTopic uses to reduce topics to `nr_topics`.

/// The square form of `n` points' condensed distances (scipy's `squareform`): both
/// halves, and 0 on the diagonal.
pub(crate) fn square(condensed: &[f64], n: usize) -> Vec<Vec<f64>> {
    let mut square = vec![vec![0.0f64; n]; n];
    let mut k = 0;
    for i in 0..n {
        for j in i + 1..n {
            square[i][j] = condensed[k];
            square[j][i] = condensed[k];
            k += 1;
        }
    }
    square
}

/// Labels `0..k` for each point. Each merge joins the two clusters with the smallest
/// average distance, and the distance to the merged cluster is the size-weighted
/// mean of the two (the Lance-Williams update for average linkage). Requires `k >= 1`.
pub(crate) fn average_linkage(dist: &[Vec<f64>], k: usize) -> Vec<usize> {
    let n = dist.len();
    let mut d = dist.to_vec();
    let mut size = vec![1usize; n];
    let mut members: Vec<Vec<usize>> = (0..n).map(|i| vec![i]).collect();
    let mut active = vec![true; n];
    let mut count = n;
    while count > k.max(1) {
        let (mut bi, mut bj, mut best) = (0, 0, f64::INFINITY);
        for i in 0..n {
            if !active[i] {
                continue;
            }
            for j in i + 1..n {
                if active[j] && d[i][j] < best {
                    best = d[i][j];
                    bi = i;
                    bj = j;
                }
            }
        }
        for m in 0..n {
            if active[m] && m != bi && m != bj {
                let v = (size[bi] as f64 * d[bi][m] + size[bj] as f64 * d[bj][m]) / (size[bi] + size[bj]) as f64;
                d[bi][m] = v;
                d[m][bi] = v;
            }
        }
        size[bi] += size[bj];
        let moved = std::mem::take(&mut members[bj]);
        members[bi].extend(moved);
        active[bj] = false;
        count -= 1;
    }
    let mut labels = vec![0; n];
    let mut next = 0;
    for i in 0..n {
        if active[i] {
            for &m in &members[i] {
                labels[m] = next;
            }
            next += 1;
        }
    }
    labels
}

/// One merge of a hierarchy, as scipy's linkage matrix row: the two clusters it joins
/// (leaves are `0..n`, merge `i` makes cluster `n + i`), the distance, and the size.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Merge {
    pub(crate) left: usize,
    pub(crate) right: usize,
    pub(crate) distance: f64,
    pub(crate) size: usize,
}

/// Ward's linkage on a condensed distance matrix, as `scipy.cluster.hierarchy.linkage(y,
/// "ward")`: the Lance-Williams update on squared distances, the merge distance being
/// the root of the squared Ward distance. Merges come out in increasing distance (ties
/// in creation order), children are ordered as scipy orders them (smaller id first),
/// and new clusters are numbered by their row.
pub(crate) fn ward(condensed: &[f64], n: usize) -> Vec<Merge> {
    let mut sq = vec![vec![0.0f64; n]; n];
    let mut k = 0;
    for i in 0..n {
        for j in i + 1..n {
            let d2 = condensed[k] * condensed[k];
            sq[i][j] = d2;
            sq[j][i] = d2;
            k += 1;
        }
    }
    let mut id: Vec<usize> = (0..n).collect();
    let mut size = vec![1usize; n];
    let mut active = vec![true; n];
    let mut created: Vec<Merge> = Vec::with_capacity(n.saturating_sub(1));
    for step in 0..n.saturating_sub(1) {
        let (mut bi, mut bj, mut best) = (0, 0, f64::INFINITY);
        for i in 0..n {
            if !active[i] {
                continue;
            }
            for j in i + 1..n {
                if active[j] && sq[i][j] < best {
                    best = sq[i][j];
                    bi = i;
                    bj = j;
                }
            }
        }
        let (a, b) = (id[bi], id[bj]);
        created.push(Merge {
            left: a.min(b),
            right: a.max(b),
            distance: best.max(0.0).sqrt(),
            size: size[bi] + size[bj],
        });
        for k in 0..n {
            if active[k] && k != bi && k != bj {
                let (si, sj, sk) = (size[bi] as f64, size[bj] as f64, size[k] as f64);
                let v = ((si + sk) * sq[bi][k] + (sj + sk) * sq[bj][k] - sk * sq[bi][bj]) / (si + sj + sk);
                sq[bi][k] = v;
                sq[k][bi] = v;
            }
        }
        size[bi] += size[bj];
        id[bi] = n + step;
        active[bj] = false;
    }
    // Sort by distance, then number the clusters by their rows, as scipy does.
    let mut order: Vec<usize> = (0..created.len()).collect();
    order.sort_by(|a, b| created[*a].distance.total_cmp(&created[*b].distance));
    let mut row_of = vec![0usize; created.len()];
    for (row, &old) in order.iter().enumerate() {
        row_of[old] = row;
    }
    let renumber = |c: usize| if c < n { c } else { n + row_of[c - n] };
    order
        .iter()
        .map(|&old| {
            let m = created[old];
            let (a, b) = (renumber(m.left), renumber(m.right));
            Merge { left: a.min(b), right: a.max(b), distance: m.distance, size: m.size }
        })
        .collect()
}

/// The leaf order that puts the smallest total distance between adjacent leaves, over
/// the orders each merge allows (the children of each merge can be swapped). Returns,
/// for each merge, whether its right child is placed first. Exact: a dynamic program
/// over each cluster's two end leaves (Bar-Joseph et al. 2001), then the best ends at
/// the root.
pub(crate) fn optimal_leaf_flips(merges: &[Merge], n: usize, dist: &[Vec<f64>]) -> Vec<bool> {
    const INF: f64 = f64::INFINITY;
    let mut leaves: Vec<Vec<usize>> = (0..n).map(|i| vec![i]).collect();
    // cost[v][a * s + b]: the least cost of an order of cluster v, from its position a to
    // position b (positions index `leaves[v]`, with the left child's leaves first).
    let mut cost: Vec<Vec<f64>> = (0..n).map(|_| vec![0.0]).collect();
    for m in merges {
        let (l, r) = (m.left, m.right);
        let (lv, rv) = (leaves[l].clone(), leaves[r].clone());
        let (ll, rl) = (lv.len(), rv.len());
        let s = ll + rl;
        let (ml, mr) = (&cost[l], &cost[r]);
        let mut c = vec![INF; s * s];
        // Left first: the left cluster runs from a to u, then the right from w to b.
        let mut g = vec![INF; ll * rl];
        for a in 0..ll {
            for w in 0..rl {
                g[a * rl + w] = (0..ll).map(|u| ml[a * ll + u] + dist[lv[u]][rv[w]]).fold(INF, f64::min);
            }
        }
        for a in 0..ll {
            for b in 0..rl {
                c[a * s + ll + b] = (0..rl).map(|w| g[a * rl + w] + mr[w * rl + b]).fold(INF, f64::min);
            }
        }
        // Right first: the right cluster runs from a to w, then the left from u to b.
        let mut h = vec![INF; rl * ll];
        for a in 0..rl {
            for u in 0..ll {
                h[a * ll + u] = (0..rl).map(|w| mr[a * rl + w] + dist[rv[w]][lv[u]]).fold(INF, f64::min);
            }
        }
        for a in 0..rl {
            for b in 0..ll {
                c[(ll + a) * s + b] = (0..ll).map(|u| h[a * ll + u] + ml[u * ll + b]).fold(INF, f64::min);
            }
        }
        let mut merged = lv;
        merged.extend(rv);
        leaves.push(merged);
        cost.push(c);
    }
    let mut right_first = vec![false; merges.len()];
    if merges.is_empty() {
        return right_first;
    }
    let root = n + merges.len() - 1;
    let s_root = leaves[root].len();
    let (mut start, mut end, mut best) = (0, 0, INF);
    for a in 0..s_root {
        for b in 0..s_root {
            let v = cost[root][a * s_root + b];
            if v < best {
                (start, end, best) = (a, b, v);
            }
        }
    }
    // Walk down from the root, choosing each join's ends.
    let mut stack = vec![(root, start, end)];
    while let Some((v, a, b)) = stack.pop() {
        if v < n {
            continue;
        }
        let i = v - n;
        let m = merges[i];
        let (l, r) = (m.left, m.right);
        let (lv, rv) = (&leaves[l], &leaves[r]);
        let (ll, rl) = (lv.len(), rv.len());
        let (ml, mr) = (&cost[l], &cost[r]);
        if a < ll {
            let bj = b - ll;
            let (u, w) = argmin_pair(ll, rl, |u, w| ml[a * ll + u] + dist[lv[u]][rv[w]] + mr[w * rl + bj]);
            stack.push((l, a, u));
            stack.push((r, w, bj));
        } else {
            let j = a - ll;
            let (w, u) = argmin_pair(rl, ll, |w, u| mr[j * rl + w] + dist[rv[w]][lv[u]] + ml[u * ll + b]);
            right_first[i] = true;
            stack.push((r, j, w));
            stack.push((l, u, b));
        }
    }
    right_first
}

/// The first pair `(x, y)` in `0..nx` by `0..ny` with the least `cost`.
fn argmin_pair(nx: usize, ny: usize, cost: impl Fn(usize, usize) -> f64) -> (usize, usize) {
    let (mut bx, mut by, mut best) = (0, 0, f64::INFINITY);
    for x in 0..nx {
        for y in 0..ny {
            let v = cost(x, y);
            if v < best {
                (bx, by, best) = (x, y, v);
            }
        }
    }
    (bx, by)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The adjacent-leaf cost of the leaf order that `flips` gives the tree.
    fn order_cost(merges: &[Merge], n: usize, flips: &[bool], dist: &[Vec<f64>]) -> f64 {
        fn leaves(node: usize, n: usize, merges: &[Merge], flips: &[bool]) -> Vec<usize> {
            if node < n {
                return vec![node];
            }
            let i = node - n;
            let (mut a, mut b) = (merges[i].left, merges[i].right);
            if flips[i] {
                std::mem::swap(&mut a, &mut b);
            }
            let mut out = leaves(a, n, merges, flips);
            out.extend(leaves(b, n, merges, flips));
            out
        }
        let order = leaves(n + merges.len() - 1, n, merges, flips);
        order.windows(2).map(|w| dist[w[0]][w[1]]).sum()
    }

    #[test]
    fn optimal_leaf_flips_reach_the_brute_force_minimum() {
        // A small deterministic family of random point sets.
        let mut seed: u64 = 12345;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 33) as f64) / ((1u64 << 31) as f64)
        };
        for trial in 0..40 {
            let n = 3 + trial % 5;
            let pts: Vec<[f64; 3]> = (0..n).map(|_| [next(), next(), next()]).collect();
            let mut dist = vec![vec![0.0; n]; n];
            let mut condensed = Vec::new();
            for i in 0..n {
                for j in i + 1..n {
                    let d = (0..3).map(|k| (pts[i][k] - pts[j][k]).powi(2)).sum::<f64>().sqrt();
                    dist[i][j] = d;
                    dist[j][i] = d;
                    condensed.push(d);
                }
            }
            let merges = ward(&condensed, n);
            let flips = optimal_leaf_flips(&merges, n, &dist);
            let got = order_cost(&merges, n, &flips, &dist);
            let mut best = f64::INFINITY;
            for mask in 0..(1u32 << (n - 1)) {
                let f: Vec<bool> = (0..n - 1).map(|i| mask >> i & 1 == 1).collect();
                best = best.min(order_cost(&merges, n, &f, &dist));
            }
            assert!((got - best).abs() < 1e-12, "trial {trial}: got {got}, best {best}");
        }
    }

    #[test]
    fn ward_matches_the_small_example_by_hand() {
        // Points at 0, 1 and 3 on a line: 0 and 1 merge at distance 1. Then cluster {0, 1}
        // joins 3 at sqrt(((1 + 1) * 3^2 + (1 + 1) * 2^2 - 1 * 1^2) / 3) = sqrt(25 / 3),
        // which is what scipy's linkage(y, "ward") gives for this y.
        let condensed = vec![1.0, 3.0, 2.0];
        let merges = ward(&condensed, 3);
        assert_eq!((merges[0].left, merges[0].right), (0, 1));
        assert!((merges[0].distance - 1.0).abs() < 1e-12);
        assert_eq!((merges[1].left, merges[1].right), (2, 3));
        let expected = (25.0f64 / 3.0).sqrt();
        assert!((merges[1].distance - expected).abs() < 1e-12, "{} vs {expected}", merges[1].distance);
        assert_eq!(merges[1].size, 3);
    }

    #[test]
    fn merges_closest_pairs_first() {
        // Points 0 and 1 are close, 2 and 3 are close, the pairs are far apart.
        let d = vec![
            vec![0.0, 0.1, 0.9, 0.8],
            vec![0.1, 0.0, 0.7, 0.9],
            vec![0.9, 0.7, 0.0, 0.2],
            vec![0.8, 0.9, 0.2, 0.0],
        ];
        let labels = average_linkage(&d, 2);
        assert_eq!(labels[0], labels[1]);
        assert_eq!(labels[2], labels[3]);
        assert_ne!(labels[0], labels[2]);
        assert_eq!(average_linkage(&d, 4), vec![0, 1, 2, 3]);
    }
}
