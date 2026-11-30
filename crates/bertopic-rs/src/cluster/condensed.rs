//! hdbscan's cluster extraction, ported from `hdbscan/_hdbscan_tree.pyx` (0.8.44): the
//! condensed tree, excess-of-mass or leaf selection, labels, membership probabilities,
//! and the cluster lookups that `approximate_predict` walks.
//!
//! `hdbscan-rs` has the same steps, but its condensed tree gives points that fall out of
//! a split the lambda at which each point merged, where hdbscan gives the lambda of the
//! split. That changes the probabilities and the stabilities, so we port these steps
//! from hdbscan's source. Each function is named after the hdbscan function it ports, and
//! clusters are numbered as hdbscan numbers them, so labels come out in hdbscan's order.

use crate::cluster::linkage::Merge;

/// How flat clusters are chosen from the condensed tree (hdbscan's
/// `cluster_selection_method`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Selection {
    /// Excess of mass: the clusters with the greatest total stability.
    #[default]
    Eom,
    /// The leaves of the condensed tree.
    Leaf,
}

/// One row of the condensed tree. `child` is a point (`child < n`, `child_size` 1) or a
/// cluster (`child_size >= min_cluster_size`), and it leaves `parent` at `lambda`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CondensedRow {
    /// The cluster the child leaves.
    pub parent: usize,
    /// The point or cluster that leaves.
    pub child: usize,
    /// 1 / (the distance at which it leaves); infinite for zero distances.
    pub lambda: f64,
    /// Number of points in the child.
    pub child_size: usize,
}

/// hdbscan's `condense_tree`: the condensed tree of `merges`, a single-linkage tree over
/// `n >= 2` points. Points are ids `0..n`, the root cluster is `n`, and new clusters are
/// numbered in creation order.
pub fn condense(merges: &[Merge], n: usize, min_cluster_size: usize) -> Vec<CondensedRow> {
    let root = 2 * (n - 1);
    let mut relabel = vec![0usize; root + 1];
    relabel[root] = n;
    let mut ignore = vec![false; root + 1];
    let mut next_label = n + 1;
    let mut rows = Vec::with_capacity(2 * n);
    let size_of = |id: usize| if id >= n { merges[id - n].size } else { 1 };

    for node in subtree(merges, n, root) {
        if ignore[node] || node < n {
            continue;
        }
        let m = merges[node - n];
        let lambda = if m.distance > 0.0 {
            1.0 / m.distance
        } else {
            f64::INFINITY
        };
        let (left, right) = (m.left, m.right);
        let (left_count, right_count) = (size_of(left), size_of(right));
        // Every point under a side that is too small falls out of `node`'s parent cluster at `lambda`.
        let fall_out =
            |side: usize, parent: usize, rows: &mut Vec<CondensedRow>, ignore: &mut [bool]| {
                for sub in subtree(merges, n, side) {
                    if sub < n {
                        rows.push(CondensedRow {
                            parent,
                            child: sub,
                            lambda,
                            child_size: 1,
                        });
                    }
                    ignore[sub] = true;
                }
            };
        if left_count >= min_cluster_size && right_count >= min_cluster_size {
            relabel[left] = next_label;
            next_label += 1;
            rows.push(CondensedRow {
                parent: relabel[node],
                child: relabel[left],
                lambda,
                child_size: left_count,
            });
            relabel[right] = next_label;
            next_label += 1;
            rows.push(CondensedRow {
                parent: relabel[node],
                child: relabel[right],
                lambda,
                child_size: right_count,
            });
        } else if left_count < min_cluster_size && right_count < min_cluster_size {
            fall_out(left, relabel[node], &mut rows, &mut ignore);
            fall_out(right, relabel[node], &mut rows, &mut ignore);
        } else if left_count < min_cluster_size {
            relabel[right] = relabel[node];
            fall_out(left, relabel[node], &mut rows, &mut ignore);
        } else {
            relabel[left] = relabel[node];
            fall_out(right, relabel[node], &mut rows, &mut ignore);
        }
    }
    rows
}

/// hdbscan's `bfs_from_hierarchy`: `start` and everything below it, breadth first.
fn subtree(merges: &[Merge], n: usize, start: usize) -> Vec<usize> {
    let mut result = Vec::new();
    let mut frontier = vec![start];
    while !frontier.is_empty() {
        result.extend_from_slice(&frontier);
        frontier = frontier
            .iter()
            .filter(|&&x| x >= n)
            .flat_map(|&x| [merges[x - n].left, merges[x - n].right])
            .collect();
    }
    result
}

/// Largest id in the tree plus one, with room for the root.
fn id_count(rows: &[CondensedRow], n: usize) -> usize {
    rows.iter()
        .map(|r| r.parent.max(r.child) + 1)
        .max()
        .unwrap_or(0)
        .max(n + 1)
}

/// hdbscan's `compute_stability`: for each cluster, the sum over its rows of
/// `(lambda - birth) * child_size`, where birth is the lambda at which the cluster formed.
fn stability(rows: &[CondensedRow], n: usize, len: usize) -> Vec<f64> {
    let mut births = vec![f64::NAN; len];
    for r in rows {
        births[r.child] = r.lambda;
    }
    births[n] = 0.0;
    let mut stability = vec![0.0; len];
    for r in rows {
        stability[r.parent] += (r.lambda - births[r.parent]) * r.child_size as f64;
    }
    stability
}

/// The clusters (ids above the root) chosen by `selection`, in ascending id order. This
/// is hdbscan's `get_clusters` with its defaults: no epsilon, no size cap, and the root
/// never selected.
pub fn select(rows: &[CondensedRow], n: usize, selection: Selection) -> Vec<usize> {
    let len = id_count(rows, n);
    let root = n;
    let max_parent = rows.iter().map(|r| r.parent).max().unwrap_or(root);
    let mut children: Vec<Vec<usize>> = vec![Vec::new(); len];
    for r in rows.iter().filter(|r| r.child >= n) {
        children[r.parent].push(r.child);
    }
    // Clusters are created parent first, so ids decrease from the leaves up to the root.
    let node_list: Vec<usize> = (root + 1..=max_parent).rev().collect();
    let mut is_cluster = vec![false; len];
    for &node in &node_list {
        is_cluster[node] = true;
    }
    match selection {
        Selection::Eom => {
            let mut stability = stability(rows, n, len);
            for &node in &node_list {
                let mut subtree_stability = 0.0;
                for &ch in &children[node] {
                    subtree_stability += stability[ch];
                }
                if subtree_stability > stability[node] {
                    is_cluster[node] = false;
                    stability[node] = subtree_stability;
                } else {
                    let mut stack = children[node].clone();
                    while let Some(sub) = stack.pop() {
                        is_cluster[sub] = false;
                        stack.extend_from_slice(&children[sub]);
                    }
                }
            }
        }
        Selection::Leaf => {
            for &node in &node_list {
                is_cluster[node] = children[node].is_empty();
            }
        }
    }
    (root + 1..len).filter(|&c| is_cluster[c]).collect()
}

/// A clustering of one condensed tree: the labels and membership probabilities of the
/// points, and the lookups `approximate_predict` walks.
#[derive(Clone, Debug)]
pub struct Clustering {
    /// Number of points.
    pub n: usize,
    /// The condensed tree.
    pub rows: Vec<CondensedRow>,
    /// Label of each point, `-1` for noise.
    pub labels: Vec<i64>,
    /// Membership strength of each point (0 for noise).
    pub probabilities: Vec<f64>,
    /// The cluster each point leaves.
    pub point_parent: Vec<usize>,
    /// The lambda at which each point leaves its cluster.
    pub point_lambda: Vec<f64>,
    /// The parent of each cluster (`usize::MAX` for the root).
    pub cluster_parent: Vec<usize>,
    /// The lambda at which each cluster leaves its parent.
    pub cluster_lambda: Vec<f64>,
    /// Label of each selected cluster and of every cluster below one (hdbscan's
    /// `cluster_map`), `-1` for the rest.
    pub cluster_label: Vec<i64>,
    /// For those clusters, the largest lambda of the selected cluster they belong to
    /// (hdbscan's `max_lambdas`).
    pub cluster_max_lambda: Vec<f64>,
}

/// hdbscan's `get_clusters` tail: label every point from the clusters `select` chose, and
/// give each its membership probability (`do_labelling`, `get_probabilities`, `cluster_map`).
pub fn cluster(rows: Vec<CondensedRow>, n: usize, selected: &[usize]) -> Clustering {
    let len = id_count(&rows, n);
    let root = n;
    let mut point_parent = vec![usize::MAX; n];
    let mut point_lambda = vec![0.0; n];
    let mut cluster_parent = vec![usize::MAX; len];
    let mut cluster_lambda = vec![0.0; len];
    let mut children: Vec<Vec<usize>> = vec![Vec::new(); len];
    for r in &rows {
        if r.child < n {
            point_parent[r.child] = r.parent;
            point_lambda[r.child] = r.lambda;
        } else {
            cluster_parent[r.child] = r.parent;
            cluster_lambda[r.child] = r.lambda;
            children[r.parent].push(r.child);
        }
    }
    let deaths = deaths(&rows, len);

    let mut label_of = vec![-1i64; len];
    for (i, &c) in selected.iter().enumerate() {
        label_of[c] = i as i64;
    }

    // do_labelling: a point belongs to the nearest selected cluster above it.
    let labels: Vec<i64> = (0..n)
        .map(|p| {
            let mut c = point_parent[p];
            loop {
                if label_of[c] >= 0 {
                    return label_of[c];
                }
                if c == root {
                    return -1;
                }
                c = cluster_parent[c];
            }
        })
        .collect();

    // get_probabilities: the point's lambda, capped at its cluster's largest lambda.
    let probabilities: Vec<f64> = (0..n)
        .map(|p| {
            if labels[p] < 0 {
                return 0.0;
            }
            let max_lambda = deaths[selected[labels[p] as usize]];
            let lambda = point_lambda[p];
            if max_lambda == 0.0 || !lambda.is_finite() {
                1.0
            } else {
                lambda.min(max_lambda) / max_lambda
            }
        })
        .collect();

    // cluster_map and max_lambdas: each selected cluster and everything below it.
    let mut cluster_label = vec![-1i64; len];
    let mut cluster_max_lambda = vec![0.0; len];
    for (i, &s) in selected.iter().enumerate() {
        let mut stack = vec![s];
        while let Some(c) = stack.pop() {
            cluster_label[c] = i as i64;
            cluster_max_lambda[c] = deaths[s];
            stack.extend_from_slice(&children[c]);
        }
    }

    Clustering {
        n,
        rows,
        labels,
        probabilities,
        point_parent,
        point_lambda,
        cluster_parent,
        cluster_lambda,
        cluster_label,
        cluster_max_lambda,
    }
}

/// hdbscan's `max_lambdas`: for each cluster, the largest lambda of the rows it is the
/// parent of.
fn deaths(rows: &[CondensedRow], len: usize) -> Vec<f64> {
    let mut deaths = vec![0.0; len];
    for r in rows {
        if r.lambda > deaths[r.parent] {
            deaths[r.parent] = r.lambda;
        }
    }
    deaths
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cluster::linkage::single_linkage;

    /// Two tight pairs far apart: points 0,1 and 2,3, with the pairs 10.0 apart.
    fn two_pairs() -> Vec<Merge> {
        single_linkage(&[(0, 1, 1.0), (2, 3, 1.0), (1, 2, 10.0)], 4)
    }

    #[test]
    fn two_pairs_form_two_selected_clusters() {
        let rows = condense(&two_pairs(), 4, 2);
        let selected = select(&rows, 4, Selection::Eom);
        assert_eq!(selected.len(), 2);
        let c = cluster(rows, 4, &selected);
        assert_eq!(c.labels, vec![0, 0, 1, 1]);
        assert_eq!(c.probabilities, vec![1.0, 1.0, 1.0, 1.0]);
    }

    #[test]
    fn small_subtrees_fall_out_as_noise() {
        // With min_cluster_size 3, neither pair is a cluster, so every point is noise.
        let rows = condense(&two_pairs(), 4, 3);
        let selected = select(&rows, 4, Selection::Eom);
        assert!(selected.is_empty());
        assert_eq!(cluster(rows, 4, &selected).labels, vec![-1, -1, -1, -1]);
    }
}
