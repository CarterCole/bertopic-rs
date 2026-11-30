//! umap-learn's transform, for points that were not in the fit.
//!
//! This follows umap-learn 0.6.0's legacy transform (the `compatibility_layout=True`
//! pipeline that BERTopic's reference fixtures use):
//!
//! 1. each new point's `n_neighbors` nearest training points, by cosine distance;
//! 2. fuzzy membership strengths to them, with `smooth_knn_dist` at local connectivity 0
//!    (so `rho = 0`) and a sum that skips the first neighbour, as umap-learn's does;
//! 3. an initial position: the membership-weighted average of those neighbours'
//!    positions, or exactly the neighbour's position when a membership is 1 (a point
//!    identical to a training point starts on it);
//! 4. pruning of memberships below `max / n_epochs`, with `n_epochs = 100` for up to
//!    10,000 new points (30 beyond that);
//! 5. the legacy SGD for `n_epochs`, moving only the new points against the fixed
//!    training positions, with a quarter of the fit's learning rate.
//!
//! The random negative samples come from this crate's generator, so placements are
//! not bit-identical to umap-learn's.

use bertopic_core::{Error, Matrix, Result};

/// Learning-rate divisor: umap-learn's transform uses `initial_alpha / 4`.
const ALPHA_DIVISOR: f64 = 4.0;
/// umap-learn's `MIN_K_DIST_SCALE`.
const MIN_K_DIST_SCALE: f64 = 1e-3;
/// umap-learn's `SMOOTH_K_TOLERANCE`.
const SMOOTH_TOLERANCE: f64 = 1e-5;
/// The gradient clip of umap-learn's `clip`.
const CLIP: f64 = 4.0;

/// What a transform needs from the fit.
pub(crate) struct Model<'a> {
    /// The training points the fit used (cosine distances are taken in the input space).
    pub train: &'a Matrix,
    /// The fitted embedding of the training points.
    pub embedding: &'a [Vec<f64>],
    /// The fitted curve parameters.
    pub a: f64,
    pub b: f64,
    /// The neighbourhood size (`n_neighbors`).
    pub n_neighbors: usize,
    /// The fit's learning rate (`initial_alpha`).
    pub learning_rate: f64,
    /// Negative samples per positive sample.
    pub negative_sample_rate: usize,
    /// Seed for the negative samples.
    pub seed: u64,
}

/// Places each row of `x` in the fitted space. An input equal to the training data
/// returns the fitted embedding, as umap-learn does.
pub(crate) fn transform(model: &Model<'_>, x: &Matrix) -> Result<Matrix> {
    let n_train = model.train.rows();
    let dim = model.embedding.first().map_or(0, Vec::len);
    if model.embedding.len() != n_train {
        return Err(Error::Shape(format!(
            "{} training rows but {} embedded",
            n_train,
            model.embedding.len()
        )));
    }
    if x.cols() != model.train.cols() {
        return Err(Error::Shape(format!(
            "transform was fitted on {} features, got {}",
            model.train.cols(),
            x.cols()
        )));
    }
    let n_new = x.rows();
    if n_new == 0 {
        return Matrix::new(0, dim, Vec::new());
    }
    // umap-learn returns the fitted embedding when the input is the training data itself
    // (it checks a hash of the input), so training points keep their fitted positions.
    if x == model.train {
        return Matrix::new(
            n_new,
            dim,
            model
                .embedding
                .iter()
                .flatten()
                .map(|&v| v as f32)
                .collect(),
        );
    }
    let k = model.n_neighbors.min(n_train);
    if k == 0 {
        return Err(Error::Param(
            "transform needs at least one training point".into(),
        ));
    }

    // 1. Nearest training points of each new point, nearest first.
    let neighbours: Vec<Vec<(usize, f64)>> = (0..n_new)
        .map(|i| nearest(x.row(i), model.train, k))
        .collect();

    // 2. Memberships. umap-learn's `smooth_knn_dist` takes the mean over every finite
    //    distance in the batch for its floor.
    let (total, count) = neighbours
        .iter()
        .flat_map(|nb| nb.iter().map(|&(_, d)| d))
        .fold((0.0f64, 0usize), |(s, c), d| (s + d, c + 1));
    let global_mean = if count > 0 { total / count as f64 } else { 0.0 };
    let target = (k as f64).log2();
    let memberships: Vec<Vec<(usize, f64)>> = neighbours
        .iter()
        .map(|nb| {
            let dists: Vec<f64> = nb.iter().map(|&(_, d)| d).collect();
            let sigma = smooth_sigma(&dists, target, MIN_K_DIST_SCALE * global_mean);
            nb.iter().map(|&(j, d)| (j, membership(d, sigma))).collect()
        })
        .collect();

    // 3. Initial positions, from the full (unpruned) memberships.
    let mut position: Vec<Vec<f64>> = memberships
        .iter()
        .map(|mem| initial_position(mem, model.embedding, dim))
        .collect();

    // 4. Prune weak edges: keep those at or above max / n_epochs.
    let n_epochs = if n_new <= 10_000 { 100 } else { 30 };
    let max_w = memberships
        .iter()
        .flatten()
        .map(|&(_, w)| w)
        .fold(0.0f64, f64::max);
    let threshold = max_w / n_epochs as f64;
    let mut edges = Vec::new();
    for (i, mem) in memberships.iter().enumerate() {
        for &(j, w) in mem {
            if w > 0.0 && w >= threshold {
                edges.push(Edge::new(i, j, max_w / w, model.negative_sample_rate));
            }
        }
    }

    // 5. The legacy SGD over the new points.
    let mut rng = XorShift::new(model.seed);
    let a = model.a;
    let b = model.b;
    let alpha0 = model.learning_rate / ALPHA_DIVISOR;
    for n in 0..n_epochs {
        let alpha = schedule(alpha0, n, n_epochs);
        for e in edges.iter_mut() {
            if e.next_sample > n as f64 {
                continue;
            }
            let head = e.head;
            let other = &model.embedding[e.tail];
            let d2 = sq_dist(&position[head], other);
            let grad_coeff = if d2 > 0.0 {
                -2.0 * a * b * d2.powf(b - 1.0) / (a * d2.powf(b) + 1.0)
            } else {
                0.0
            };
            for (cur, &oth) in position[head].iter_mut().zip(other) {
                let grad = clip(grad_coeff * (*cur - oth));
                *cur += grad * alpha;
            }
            e.next_sample += e.epochs_per_sample;

            let n_neg = ((n as f64 - e.next_negative) / e.epochs_per_negative).trunc() as i64;
            for _ in 0..n_neg.max(0) {
                let kk = rng.below(n_train);
                let other = &model.embedding[kk];
                let d2 = sq_dist(&position[head], other);
                let grad_coeff = if d2 > 0.0 {
                    2.0 * b / ((0.001 + d2) * (a * d2.powf(b) + 1.0))
                } else if head == kk {
                    continue;
                } else {
                    0.0
                };
                if grad_coeff > 0.0 {
                    for (cur, &oth) in position[head].iter_mut().zip(other) {
                        let grad = clip(grad_coeff * (*cur - oth));
                        *cur += grad * alpha;
                    }
                }
            }
            e.next_negative += n_neg as f64 * e.epochs_per_negative;
        }
    }

    Matrix::new(
        n_new,
        dim,
        position.into_iter().flatten().map(|v| v as f32).collect(),
    )
}

/// A directed membership edge with umap-learn's epoch bookkeeping.
struct Edge {
    head: usize,
    tail: usize,
    epochs_per_sample: f64,
    epochs_per_negative: f64,
    next_sample: f64,
    next_negative: f64,
}

impl Edge {
    /// An edge whose epochs between samples are `epochs_per_sample` (umap-learn's
    /// `make_epochs_per_sample`, which is `max_w / w`).
    fn new(head: usize, tail: usize, epochs_per_sample: f64, negative_sample_rate: usize) -> Edge {
        let epochs_per_negative = epochs_per_sample / negative_sample_rate.max(1) as f64;
        Edge {
            head,
            tail,
            epochs_per_sample,
            epochs_per_negative,
            next_sample: epochs_per_sample,
            next_negative: epochs_per_negative,
        }
    }
}

/// The `n`th epoch's learning rate in umap-learn's legacy schedule: the first two
/// epochs use the initial rate, then it decays linearly.
fn schedule(alpha0: f64, n: usize, n_epochs: usize) -> f64 {
    if n == 0 {
        alpha0
    } else {
        alpha0 * (1.0 - (n - 1) as f64 / n_epochs as f64).max(0.0)
    }
}

/// The `k` training points nearest to `q` by cosine distance, nearest first (ties by index).
fn nearest(q: &[f32], train: &Matrix, k: usize) -> Vec<(usize, f64)> {
    let mut d: Vec<(usize, f64)> = train
        .iter_rows()
        .enumerate()
        .map(|(j, r)| (j, cosine_distance(q, r)))
        .collect();
    d.sort_by(|x, y| x.1.total_cmp(&y.1).then(x.0.cmp(&y.0)));
    d.truncate(k);
    d
}

/// umap-learn's cosine distance: identical vectors are at distance 0; a zero vector is
/// at distance 0 from another zero vector and 1 from anything else.
fn cosine_distance(a: &[f32], b: &[f32]) -> f64 {
    if a == b {
        return 0.0;
    }
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (x, y) in a.iter().zip(b) {
        let (x, y) = (f64::from(*x), f64::from(*y));
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    if na == 0.0 && nb == 0.0 {
        0.0
    } else if na == 0.0 || nb == 0.0 {
        1.0
    } else {
        (1.0 - dot / (na.sqrt() * nb.sqrt())).max(0.0)
    }
}

/// umap-learn's `smooth_knn_dist` for one row, at local connectivity 0 (so `rho = 0`):
/// a binary search for the bandwidth whose memberships sum to `log2(k)`, with the sum
/// over the neighbours after the first, and the bandwidth floored at `floor`.
fn smooth_sigma(dists: &[f64], target: f64, floor: f64) -> f64 {
    let (mut lo, mut hi, mut mid) = (0.0f64, f64::MAX, 1.0f64);
    for _ in 0..64 {
        let psum: f64 = dists
            .iter()
            .skip(1)
            .map(|&d| if d > 0.0 { (-d / mid).exp() } else { 1.0 })
            .sum();
        if (psum - target).abs() < SMOOTH_TOLERANCE {
            break;
        }
        if psum > target {
            hi = mid;
            mid = (lo + hi) / 2.0;
        } else {
            lo = mid;
            mid = if hi >= f64::MAX {
                mid * 2.0
            } else {
                (lo + hi) / 2.0
            };
        }
    }
    mid.max(floor)
}

/// The membership of a point at distance `d` with bandwidth `sigma` (rho = 0).
fn membership(d: f64, sigma: f64) -> f64 {
    if sigma == 0.0 || d <= 0.0 {
        1.0
    } else {
        (-d / sigma).exp()
    }
}

/// umap-learn's `init_graph_transform` for one row: the position of an exact
/// (membership 1) neighbour if there is one, otherwise the membership-weighted average.
fn initial_position(mem: &[(usize, f64)], embedding: &[Vec<f64>], dim: usize) -> Vec<f64> {
    if let Some(&(j, _)) = mem.iter().find(|&&(_, w)| w == 1.0) {
        return embedding[j].clone();
    }
    let total: f64 = mem.iter().map(|&(_, w)| w).sum();
    let mut out = vec![0.0f64; dim];
    if total > 0.0 {
        for &(j, w) in mem {
            for (o, &e) in out.iter_mut().zip(&embedding[j]) {
                *o += w / total * e;
            }
        }
    }
    out
}

fn sq_dist(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum()
}

fn clip(v: f64) -> f64 {
    v.clamp(-CLIP, CLIP)
}

/// A small deterministic generator (xorshift64*), seeded from the fit's seed.
struct XorShift(u64);

impl XorShift {
    fn new(seed: u64) -> XorShift {
        XorShift(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schedule_matches_the_legacy_recurrence() {
        // umap-learn: schedule[0] = a0, then alpha = a0 * (1 - n/N) is used from n = 1.
        assert_eq!(schedule(1.0, 0, 100), 1.0);
        assert_eq!(schedule(1.0, 1, 100), 1.0);
        assert!((schedule(1.0, 2, 100) - (1.0 - 1.0 / 100.0)).abs() < 1e-12);
    }

    #[test]
    fn smoothing_matches_a_direct_solve() {
        // The memberships of the neighbours after the first must sum to log2(k).
        let dists = [0.0, 0.2, 0.4, 0.8];
        let target = 4.0f64.log2();
        let sigma = smooth_sigma(&dists, target, 0.0);
        let psum: f64 = dists
            .iter()
            .skip(1)
            .map(|&d| if d > 0.0 { (-d / sigma).exp() } else { 1.0 })
            .sum();
        assert!((psum - target).abs() < 1e-4, "psum {psum}");
    }

    #[test]
    fn identical_points_have_zero_distance() {
        let v = [1.0f32, 2.0, 3.0];
        assert_eq!(cosine_distance(&v, &v), 0.0);
        assert!((cosine_distance(&[1.0, 0.0], &[0.0, 1.0]) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn exact_neighbour_sets_the_initial_position() {
        let emb = vec![vec![1.0, 1.0], vec![5.0, 5.0]];
        assert_eq!(
            initial_position(&[(1, 1.0), (0, 0.3)], &emb, 2),
            vec![5.0, 5.0]
        );
        let avg = initial_position(&[(0, 0.5), (1, 0.5)], &emb, 2);
        assert!((avg[0] - 3.0).abs() < 1e-12);
    }
    fn rows_f64(m: &Matrix) -> Vec<Vec<f64>> {
        m.iter_rows()
            .map(|r| r.iter().map(|&v| f64::from(v)).collect())
            .collect()
    }

    /// The `k` items nearest to `q` among `pts` (by squared Euclidean distance).
    fn nearest_in(q: &[f64], pts: &[Vec<f64>], k: usize) -> Vec<usize> {
        let mut d: Vec<(usize, f64)> = pts
            .iter()
            .enumerate()
            .map(|(j, p)| (j, sq_dist(q, p)))
            .collect();
        d.sort_by(|x, y| x.1.total_cmp(&y.1).then(x.0.cmp(&y.0)));
        d.into_iter().take(k).map(|(j, _)| j).collect()
    }

    /// The `k` documents nearest to `q` by cosine distance.
    fn nearest_doc(q: &[f32], docs: &Matrix, k: usize) -> Vec<usize> {
        nearest(q, docs, k).into_iter().map(|(j, _)| j).collect()
    }

    fn overlap(a: &[Vec<usize>], b: &[Vec<usize>]) -> f64 {
        let total: f64 = a
            .iter()
            .zip(b)
            .map(|(x, y)| x.iter().filter(|j| y.contains(j)).count() as f64 / x.len() as f64)
            .sum();
        total / a.len() as f64
    }

    /// The port on umap-learn's own fit, against umap-learn's transform of the same
    /// held-out words. Reports how far the placements differ, the seed-to-seed spread
    /// of the port (the noise floor), and the held-out 15-NN overlap for each.
    #[test]
    fn port_on_umap_learns_fit_agrees_with_umap_learns_transform() {
        use bertopic_core::{load_fixture, load_matrix_fixture};
        let docs: Matrix = load_matrix_fixture("shared/embeddings.json", "embeddings").unwrap();
        let reduced: Matrix = load_matrix_fixture("shared/pipeline.json", "reduced").unwrap();
        let words: Matrix =
            load_matrix_fixture("shared/vocab_embeddings.json", "embeddings").unwrap();
        let reference: Matrix =
            load_matrix_fixture("bertopic-reduce/umap_transform.json", "transform").unwrap();
        let held: Vec<usize> = load_fixture::<serde_json::Value>(
            "bertopic-reduce/umap_transform.json",
        )
        .unwrap()["held_out_indices"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as usize)
            .collect();
        let w = words.select_rows(&held);
        let emb = rows_f64(&reduced);
        let model = |seed| Model {
            train: &docs,
            embedding: &emb,
            a: 1.932_808_397_545_408,
            b: 0.790_494_973_590_513_9,
            n_neighbors: 15,
            learning_rate: 1.0,
            negative_sample_rate: 5,
            seed,
        };
        let ours = transform(&model(42), &w).unwrap();
        let other_seed = transform(&model(43), &w).unwrap();

        let dist = |a: &Matrix, b: &Matrix| -> Vec<f64> {
            let mut v: Vec<f64> = (0..a.rows())
                .map(|i| {
                    a.row(i)
                        .iter()
                        .zip(b.row(i))
                        .map(|(x, y)| f64::from(x - y).powi(2))
                        .sum::<f64>()
                        .sqrt()
                })
                .collect();
            v.sort_by(f64::total_cmp);
            v
        };
        let median = |v: &[f64]| v[v.len() / 2];
        let umap_vs_port = dist(&ours, &reference);
        let seed_spread = dist(&ours, &other_seed);

        let input_nn: Vec<Vec<usize>> = (0..w.rows())
            .map(|i| nearest_doc(w.row(i), &docs, 15))
            .collect();
        let out_nn = |m: &Matrix| -> Vec<Vec<usize>> {
            rows_f64(m)
                .iter()
                .map(|q| nearest_in(q, &emb, 15))
                .collect()
        };
        let port_overlap = overlap(&out_nn(&ours), &input_nn);
        let umap_overlap = overlap(&out_nn(&reference), &input_nn);
        // Mean and spread of the overlap over five seeds, so one draw is not the answer.
        let seed_overlaps: Vec<f64> = (42..47)
            .map(|s| overlap(&out_nn(&transform(&model(s), &w).unwrap()), &input_nn))
            .collect();
        let mean = seed_overlaps.iter().sum::<f64>() / seed_overlaps.len() as f64;
        println!(
            "held-out words on umap-learn's fit: placement difference from umap-learn median {:.4}; \
             port seed 42 vs 43 median {:.4}; 15-NN overlap with input neighbours: port seed 42 {:.4} \
             (seeds 42-46 mean {:.4}, min {:.4}, max {:.4}), umap-learn {:.4}",
            median(&umap_vs_port),
            median(&seed_spread),
            port_overlap,
            mean,
            seed_overlaps.iter().cloned().fold(f64::INFINITY, f64::min),
            seed_overlaps
                .iter()
                .cloned()
                .fold(f64::NEG_INFINITY, f64::max),
            umap_overlap
        );

        // Training documents (all but the last, so the shortcut does not apply): the
        // port's self-nearest fraction on umap-learn's fit, against umap-learn's 0.686.
        let subset_rows = rows_f64(&docs);
        let train_pts = &subset_rows[..239];
        let subset_docs = docs.select_rows(&(0..239).collect::<Vec<_>>());
        let placed = transform(&model(42), &subset_docs).unwrap();
        let self_hits = (0..239)
            .filter(|&i| nearest_in(&rows_f64(&placed)[i], &emb, 1)[0] == i)
            .count();
        println!(
            "training subset on umap-learn's fit: port self-nearest {:.4}; umap-learn 0.6862",
            self_hits as f64 / 239.0
        );
        let _ = train_pts;
    }
}
