//! k-means with k-means++ seeding, as a `Clusterer`.

use bertopic_core::{Clusterer, Error, Matrix, Prediction, Result, Topic};

/// k-means clustering: k-means++ seeding (from a seed, so runs repeat), then Lloyd's
/// iterations until the assignments stop changing. `predict` gives each new point the
/// label of its nearest centroid, and there are no outliers.
#[derive(Clone, Debug)]
pub struct KMeans {
    n_clusters: usize,
    seed: u64,
    max_iter: usize,
    centroids: Option<Vec<Vec<f64>>>,
}

impl KMeans {
    /// k-means with `n_clusters` clusters, seed 0 and at most 300 iterations.
    pub fn new(n_clusters: usize) -> Self {
        KMeans {
            n_clusters,
            seed: 0,
            max_iter: 300,
            centroids: None,
        }
    }

    /// Set the seed for k-means++ seeding.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Set the iteration cap.
    pub fn with_max_iter(mut self, max_iter: usize) -> Self {
        self.max_iter = max_iter;
        self
    }

    /// The centroids from the last fit, one per cluster.
    pub fn centroids(&self) -> Option<&[Vec<f64>]> {
        self.centroids.as_deref()
    }
}

impl Clusterer for KMeans {
    fn fit_predict(&mut self, x: &Matrix) -> Result<Prediction> {
        let k = self.n_clusters;
        let (n, d) = (x.rows(), x.cols());
        if k == 0 {
            return Err(Error::Param("n_clusters must be at least 1".into()));
        }
        if n < k {
            return Err(Error::Shape(format!("{n} points for {k} clusters")));
        }
        let points: Vec<Vec<f64>> = x
            .iter_rows()
            .map(|r| r.iter().map(|&v| f64::from(v)).collect())
            .collect();
        let mut rng = SplitMix64(self.seed);

        // k-means++: each new centre is a point drawn with probability proportional to its squared distance to the nearest centre so far.
        let mut centres = vec![points[rng.below(n)].clone()];
        let mut nearest_sq: Vec<f64> = points.iter().map(|p| sq_dist(p, &centres[0])).collect();
        while centres.len() < k {
            let total: f64 = nearest_sq.iter().sum();
            let chosen = if total > 0.0 {
                let mut target = rng.next_f64() * total;
                let mut chosen = n - 1;
                for (i, &w) in nearest_sq.iter().enumerate() {
                    if target < w {
                        chosen = i;
                        break;
                    }
                    target -= w;
                }
                chosen
            } else {
                rng.below(n)
            };
            centres.push(points[chosen].clone());
            let last = centres.last().expect("just pushed");
            for (i, p) in points.iter().enumerate() {
                nearest_sq[i] = nearest_sq[i].min(sq_dist(p, last));
            }
        }

        // Lloyd's iterations.
        let mut labels = vec![usize::MAX; n];
        for _ in 0..self.max_iter {
            let mut changed = false;
            for (i, p) in points.iter().enumerate() {
                let best = nearest(p, &centres);
                if labels[i] != best {
                    labels[i] = best;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
            let mut sums = vec![vec![0.0; d]; k];
            let mut counts = vec![0usize; k];
            for (p, &l) in points.iter().zip(&labels) {
                counts[l] += 1;
                for (s, v) in sums[l].iter_mut().zip(p) {
                    *s += v;
                }
            }
            for c in 0..k {
                if counts[c] > 0 {
                    for (cv, s) in centres[c].iter_mut().zip(&sums[c]) {
                        *cv = s / counts[c] as f64;
                    }
                }
            }
        }

        self.centroids = Some(centres);
        Ok(Prediction {
            topics: labels.iter().map(|&l| l as Topic).collect(),
            probabilities: None,
        })
    }

    fn predict(&self, x: &Matrix) -> Result<Prediction> {
        let centres = self.centroids.as_ref().ok_or(Error::NotFitted("KMeans"))?;
        if x.cols() != centres[0].len() {
            return Err(Error::Shape(format!(
                "{} columns for centroids of width {}",
                x.cols(),
                centres[0].len()
            )));
        }
        let topics = x
            .iter_rows()
            .map(|r| {
                let p: Vec<f64> = r.iter().map(|&v| f64::from(v)).collect();
                nearest(&p, centres) as Topic
            })
            .collect();
        Ok(Prediction {
            topics,
            probabilities: None,
        })
    }
}

fn sq_dist(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum()
}

/// Index of the centre nearest `p` (the first, on ties).
fn nearest(p: &[f64], centres: &[Vec<f64>]) -> usize {
    let mut best = (f64::INFINITY, 0);
    for (c, centre) in centres.iter().enumerate() {
        let d = sq_dist(p, centre);
        if d < best.0 {
            best = (d, c);
        }
    }
    best.1
}

/// SplitMix64: a small generator with a fixed sequence, so seeded runs match on every platform.
#[derive(Clone, Debug)]
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A uniform value in `[0, 1)`.
    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    /// A uniform index below `n` (`n > 0`).
    fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn blobs() -> Matrix {
        let mut rows = Vec::new();
        for i in 0..20 {
            let jitter = (i % 5) as f32 * 0.01;
            rows.push(vec![jitter, jitter]);
            rows.push(vec![10.0 + jitter, 10.0 - jitter]);
            rows.push(vec![-10.0 - jitter, 5.0 + jitter]);
        }
        Matrix::from_rows(&rows).unwrap()
    }

    #[test]
    fn recovers_separated_blobs() {
        let x = blobs();
        let mut km = KMeans::new(3).with_seed(7);
        let p = km.fit_predict(&x).unwrap();
        // Rows cycle through the three blobs, so the labels must cycle too.
        assert_eq!(p.topics[0], p.topics[3]);
        assert_eq!(p.topics[1], p.topics[4]);
        assert_eq!(p.topics[2], p.topics[5]);
        let mut distinct: Vec<Topic> = p.topics[..3].to_vec();
        distinct.sort_unstable();
        distinct.dedup();
        assert_eq!(distinct.len(), 3);
        let again = km
            .predict(&Matrix::from_rows(&[vec![9.9, 10.1]]).unwrap())
            .unwrap();
        assert_eq!(again.topics[0], p.topics[1]);
    }

    #[test]
    fn same_seed_gives_same_clusters() {
        let x = blobs();
        let a = KMeans::new(3).with_seed(11).fit_predict(&x).unwrap();
        let b = KMeans::new(3).with_seed(11).fit_predict(&x).unwrap();
        assert_eq!(a.topics, b.topics);
    }

    #[test]
    fn rejects_bad_sizes() {
        let x = blobs();
        assert!(KMeans::new(0).fit_predict(&x).is_err());
        assert!(KMeans::new(1000).fit_predict(&x).is_err());
        assert!(KMeans::new(2).predict(&x).is_err());
    }
}
