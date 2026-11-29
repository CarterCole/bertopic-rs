//! Average-linkage agglomerative clustering on a precomputed distance matrix, cut to
//! `k` clusters: the merge rule of `AgglomerativeClustering(linkage="average")` that
//! BERTopic uses to reduce topics to `nr_topics`.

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

#[cfg(test)]
mod tests {
    use super::*;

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
