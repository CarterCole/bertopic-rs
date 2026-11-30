//! The single-linkage tree of a minimum spanning tree, as hdbscan builds it.

/// One merge of the single-linkage tree, in scipy's linkage layout: clusters `left`
/// and `right` join at `distance` into one of `size` points. Ids below `n` are single
/// points, and merge `i` creates the cluster with id `n + i`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Merge {
    /// Id of the first cluster joined.
    pub left: usize,
    /// Id of the second cluster joined.
    pub right: usize,
    /// Mutual-reachability distance at which the two join.
    pub distance: f64,
    /// Number of points in the joined cluster.
    pub size: usize,
}

/// Single-linkage merges of the minimum spanning tree `edges` (`(u, v, weight)` over
/// `n` points), as hdbscan's `_hdbscan_linkage.label` computes them: edges are taken in
/// order of weight, and equal weights keep their input order.
pub fn single_linkage(edges: &[(usize, usize, f64)], n: usize) -> Vec<Merge> {
    let mut sorted = edges.to_vec();
    sorted.sort_by(|a, b| a.2.total_cmp(&b.2));
    let nodes = (2 * n).saturating_sub(1);
    let mut parent: Vec<usize> = (0..nodes).collect();
    let mut size: Vec<usize> = (0..nodes).map(|i| usize::from(i < n)).collect();
    let mut merges = Vec::with_capacity(sorted.len());
    for (i, (u, v, weight)) in sorted.into_iter().enumerate() {
        let (a, b) = (find(&mut parent, u), find(&mut parent, v));
        let joined = size[a] + size[b];
        merges.push(Merge {
            left: a,
            right: b,
            distance: weight,
            size: joined,
        });
        let id = n + i;
        parent[a] = id;
        parent[b] = id;
        size[id] = joined;
    }
    merges
}

/// The current cluster containing `x`, with path halving.
fn find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merges_follow_scipy_numbering() {
        // Points 0 and 1 join at 1.0 (node 3); node 3 and point 2 join at 3.0 (node 4).
        let merges = single_linkage(&[(1, 2, 3.0), (0, 1, 1.0)], 3);
        assert_eq!(merges.len(), 2);
        assert_eq!(
            merges[0],
            Merge {
                left: 0,
                right: 1,
                distance: 1.0,
                size: 2
            }
        );
        assert_eq!(
            merges[1],
            Merge {
                left: 3,
                right: 2,
                distance: 3.0,
                size: 3
            }
        );
    }
}
