use crate::dimensionality::rune_umap::rng::Rng;

pub struct OptimizeParams {
    pub n: usize,
    pub nc: usize,
    pub a: f64,
    pub b: f64,
    pub initial_lr: f64,
    pub n_epochs: usize,
    pub negative_sample_rate: usize,
}

/// Initialises the embedding uniformly in `[−10, 10]^n_components`.
pub fn init_random(n: usize, n_components: usize, rng: &mut Rng) -> Vec<f64> {
    (0..n * n_components)
        .map(|_| (rng.next_f64() - 0.5) * 20.0)
        .collect()
}

/// Runs the UMAP SGD optimisation on the flat embedding buffer.
///
/// For each epoch, iterates over all edges and samples those whose scheduling
/// counter has elapsed. Each sampled edge generates one attractive (positive)
/// gradient step and `negative_sample_rate` repulsive (negative) steps.
#[allow(
    clippy::cast_precision_loss,
    reason = "counts and indices stay far below 2^52, so the f64 conversion is exact"
)]
#[allow(
    clippy::many_single_char_names,
    reason = "short names follow the textbook notation"
)]
pub fn optimize(
    embedding: &mut [f64],
    edges: &[(usize, usize, f64)],
    p: &OptimizeParams,
    rng: &mut Rng,
) {
    let (n, nc, a, b, initial_lr, n_epochs, negative_sample_rate) = (
        p.n,
        p.nc,
        p.a,
        p.b,
        p.initial_lr,
        p.n_epochs,
        p.negative_sample_rate,
    );
    if edges.is_empty() {
        return;
    }
    // umap-learn's legacy SGD walks the symmetric graph in COO order: both directions
    // of every edge, by head then tail. Each sample moves both ends and repels the head.
    let mut edges: Vec<(usize, usize, f64)> = edges
        .iter()
        .flat_map(|&(i, j, w)| [(i, j, w), (j, i, w)])
        .collect();
    edges.sort_unstable_by(|x, y| x.0.cmp(&y.0).then(x.1.cmp(&y.1)));

    let max_w = edges.iter().map(|(_, _, w)| *w).fold(0.0_f64, f64::max);
    let eps_per: Vec<f64> = edges.iter().map(|(_, _, w)| max_w / w).collect();
    let mut next_sample_at: Vec<f64> = eps_per.clone();
    // umap-learn's negative-sample schedule: an edge sampled at epoch e draws
    // floor((e - next_negative) / eps_negative) negatives, eps_negative = eps / rate.
    let rate = negative_sample_rate as f64;
    let eps_neg: Vec<f64> = eps_per.iter().map(|e| e / rate).collect();
    let mut next_negative_at: Vec<f64> = eps_neg.clone();

    for epoch in 0..n_epochs {
        // umap-learn's 0.5.x schedule: the first two epochs use the initial rate, then linear decay.
        let lr = if epoch == 0 {
            initial_lr
        } else {
            initial_lr * (1.0 - (epoch - 1) as f64 / n_epochs as f64).max(0.0)
        };
        let epoch_f = epoch as f64;

        for k in 0..edges.len() {
            if next_sample_at[k] > epoch_f {
                continue;
            }
            next_sample_at[k] += eps_per[k];

            let (i, j, _) = edges[k];
            attractive_step(embedding, i, j, nc, a, b, lr);

            #[allow(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "a small non-negative count, truncated as umap-learn's int()"
            )]
            let n_neg = ((epoch_f - next_negative_at[k]) / eps_neg[k]).max(0.0) as usize;
            next_negative_at[k] += n_neg as f64 * eps_neg[k];
            for _ in 0..n_neg {
                // Drawn from all n points; drawing the head itself is a no-op, as in
                // umap-learn.
                let neg_j = rng.next_usize(n);
                if neg_j != i {
                    repulsive_step(embedding, i, neg_j, nc, a, b, lr);
                }
            }
        }
    }
}

/// Parameters for [`optimize_transform`].
pub struct TransformParams {
    pub n_train: usize,
    pub nc: usize,
    pub a: f64,
    pub b: f64,
    pub initial_lr: f64,
    pub n_epochs: usize,
    pub negative_sample_rate: usize,
}

/// Optimises new-point embeddings with training points held fixed.
///
/// `new_flat`: mutable flat buffer for new points (`n_new × nc`).
/// `train_flat`: immutable flat buffer for training points (`n_train × nc`).
/// `nn_edges`: directed edges `(i_new, j_train, weight)`.
#[allow(
    clippy::cast_precision_loss,
    reason = "counts and indices stay far below 2^52, so the f64 conversion is exact"
)]
pub fn optimize_transform(
    new_flat: &mut [f64],
    train_flat: &[f64],
    nn_edges: &[(usize, usize, f64)],
    p: &TransformParams,
    rng: &mut Rng,
) {
    let (n_train, nc, a, b, initial_lr, n_epochs, neg_rate) = (
        p.n_train,
        p.nc,
        p.a,
        p.b,
        p.initial_lr,
        p.n_epochs,
        p.negative_sample_rate,
    );
    if nn_edges.is_empty() {
        return;
    }

    let max_w = nn_edges.iter().map(|(_, _, w)| *w).fold(0.0_f64, f64::max);
    let eps_per: Vec<f64> = nn_edges.iter().map(|(_, _, w)| max_w / w).collect();
    let mut next_sample_at: Vec<f64> = eps_per.clone();

    for epoch in 0..n_epochs {
        let lr = initial_lr * (1.0 - epoch as f64 / n_epochs as f64).max(0.0);
        let epoch_f = epoch as f64;

        for k in 0..nn_edges.len() {
            if next_sample_at[k] > epoch_f {
                continue;
            }
            next_sample_at[k] += eps_per[k];

            let (i_new, j_train, _) = nn_edges[k];
            attractive_step_fixed(new_flat, train_flat, i_new, j_train, nc, a, b, lr);

            for _ in 0..neg_rate {
                let neg_j = sample_negative(rng, n_train, usize::MAX);
                repulsive_step_fixed(new_flat, train_flat, i_new, neg_j, nc, a, b, lr);
            }
        }
    }
}

const fn sample_negative(rng: &mut Rng, n: usize, exclude: usize) -> usize {
    loop {
        let candidate = rng.next_usize(n);
        if candidate != exclude {
            return candidate;
        }
    }
}

/// Attractive step: moves `y_i` toward `y_j`, and `y_j` toward `y_i`.
#[allow(
    clippy::too_many_arguments,
    reason = "hot inner-loop helper; a parameter struct would only add indirection"
)]
fn attractive_step(embedding: &mut [f64], i: usize, j: usize, nc: usize, a: f64, b: f64, lr: f64) {
    let d_sq = sq_dist_same(embedding, i, j, nc);

    let grad_coeff = if d_sq > 0.0 {
        -2.0 * a * b * d_sq.powf(b - 1.0) / a.mul_add(d_sq.powf(b), 1.0)
    } else {
        0.0
    };

    // Each coordinate's gradient depends only on that coordinate's difference,
    // so updating in place (no scratch buffer) is equivalent.
    for d in 0..nc {
        let diff = embedding[i * nc + d] - embedding[j * nc + d];
        let grad = (grad_coeff * diff).clamp(-4.0, 4.0);
        embedding[i * nc + d] = lr.mul_add(grad, embedding[i * nc + d]);
        embedding[j * nc + d] = lr.mul_add(-grad, embedding[j * nc + d]);
    }
}

/// Attractive step for transform: moves `y_i` (new) toward fixed `y_j` (train).
#[allow(clippy::too_many_arguments)]
fn attractive_step_fixed(
    new_flat: &mut [f64],
    train_flat: &[f64],
    i: usize,
    j: usize,
    nc: usize,
    a: f64,
    b: f64,
    lr: f64,
) {
    let d_sq = sq_dist_cross(new_flat, train_flat, i, j, nc);

    let grad_coeff = if d_sq > 0.0 {
        -2.0 * a * b * d_sq.powf(b - 1.0) / a.mul_add(d_sq.powf(b), 1.0)
    } else {
        0.0
    };

    for d in 0..nc {
        let diff = new_flat[i * nc + d] - train_flat[j * nc + d];
        let grad = (grad_coeff * diff).clamp(-4.0, 4.0);
        new_flat[i * nc + d] = lr.mul_add(grad, new_flat[i * nc + d]);
    }
}

/// Repulsive step: moves `y_i` away from `y_j` (only `y_i` updated).
#[allow(
    clippy::too_many_arguments,
    reason = "hot inner-loop helper; a parameter struct would only add indirection"
)]
fn repulsive_step(embedding: &mut [f64], i: usize, j: usize, nc: usize, a: f64, b: f64, lr: f64) {
    let d_sq = sq_dist_same(embedding, i, j, nc).max(1e-12);

    let grad_coeff = 2.0 * b / ((0.001 + d_sq) * a.mul_add(d_sq.powf(b), 1.0));

    for d in 0..nc {
        let diff = embedding[i * nc + d] - embedding[j * nc + d];
        let grad = (grad_coeff * diff).clamp(-4.0, 4.0);
        embedding[i * nc + d] = lr.mul_add(grad, embedding[i * nc + d]);
    }
}

/// Repulsive step for transform: moves new-point `y_i` away from fixed train `y_j`.
#[allow(clippy::too_many_arguments)]
fn repulsive_step_fixed(
    new_flat: &mut [f64],
    train_flat: &[f64],
    i: usize,
    j: usize,
    nc: usize,
    a: f64,
    b: f64,
    lr: f64,
) {
    let d_sq = sq_dist_cross(new_flat, train_flat, i, j, nc).max(1e-12);

    let grad_coeff = 2.0 * b / ((0.001 + d_sq) * a.mul_add(d_sq.powf(b), 1.0));

    for d in 0..nc {
        let diff = new_flat[i * nc + d] - train_flat[j * nc + d];
        let grad = (grad_coeff * diff).clamp(-4.0, 4.0);
        new_flat[i * nc + d] = lr.mul_add(grad, new_flat[i * nc + d]);
    }
}

fn sq_dist_same(embedding: &[f64], i: usize, j: usize, nc: usize) -> f64 {
    (0..nc)
        .map(|d| {
            let diff = embedding[i * nc + d] - embedding[j * nc + d];
            diff * diff
        })
        .sum()
}

fn sq_dist_cross(a: &[f64], b: &[f64], i: usize, j: usize, nc: usize) -> f64 {
    (0..nc)
        .map(|d| {
            let diff = a[i * nc + d] - b[j * nc + d];
            diff * diff
        })
        .sum()
}
