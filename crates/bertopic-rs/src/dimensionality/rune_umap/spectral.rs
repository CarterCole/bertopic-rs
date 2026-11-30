//! umap-learn 0.6.0's spectral initialisation (`umap.spectral.spectral_layout`, legacy
//! `compatibility_layout=True` path) and the scaling `simplicial_set_embedding` applies
//! to it before the SGD.
//!
//! For a connected graph the layout is eigenvectors `1..=dim` of the symmetrically
//! normalised Laplacian `L = I − D^(−1/2) W D^(−1/2)`, in ascending order of eigenvalue,
//! skipping the trivial one (`sqrt(degree)`, eigenvalue 0). umap-learn gets them from
//! scipy's ARPACK `eigsh(L, k, which="SM", tol=1e-4, v0=ones)`; here a thick-restart
//! Lanczos method (Wu & Simon, 2000) with full reorthogonalisation finds the same
//! eigenvectors, as the largest eigenvalues of `A = I − L`, from the same `v0 = ones`.
//! A disconnected graph is laid out per component as umap-learn's
//! `multi_component_layout` does.

use crate::dimensionality::rune_umap::distance::Metric;
use crate::dimensionality::rune_umap::rng::Rng;

/// Residual target for the Lanczos Ritz pairs, relative to the eigenvalue. Tighter than
/// scipy's `tol=1e-4`, which is still accepted when the restart budget runs out.
const TOL: f64 = 1e-10;
/// scipy's `eigsh(tol=1e-4)` as umap-learn calls it: below this the solve has failed.
const ACCEPT_TOL: f64 = 1e-4;
/// Graphs with at most this many vertices are solved densely (cyclic Jacobi).
const DENSE_MAX: usize = 48;
/// Upper bound on the Lanczos basis (unless `2 * (dim + 1) + 1` needs more), to bound
/// memory on very large graphs. scipy uses `max(2k + 1, sqrt(n))` with no bound.
const MAX_NCV: usize = 100;

/// umap-learn's `spectral_layout`: a row-major `n × dim` layout of the graph on `n`
/// vertices with undirected `edges` `(i, j, w)`, `i < j`. `points` and `metric` place
/// the components of a disconnected graph relative to each other.
///
/// Falls back to uniform noise in `[−10, 10]` where umap-learn does: fewer than
/// `dim + 1` vertices, or an eigensolver that does not converge.
pub fn spectral_layout(
    points: &[Vec<f64>],
    metric: Metric,
    edges: &[(usize, usize, f64)],
    n: usize,
    dim: usize,
    rng: &mut Rng,
) -> Vec<f64> {
    let (count, labels) = connected_components(edges, n);
    if count > 1 {
        return multi_component_layout(points, metric, edges, &labels, count, dim, rng);
    }
    laplacian_eigenvectors(edges, n, dim).unwrap_or_else(|| uniform(n * dim, 10.0, rng))
}

/// umap-learn's `noisy_scale_coords(max_coord=10, noise=1e-4)`: scales the layout so its
/// largest `|x|` is 10 and adds Gaussian noise with standard deviation `1e-4`.
pub fn noisy_scale(coords: &mut [f64], rng: &mut Rng) {
    let max_abs = coords.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    let expansion = if max_abs > 0.0 { 10.0 / max_abs } else { 1.0 };
    for x in coords.iter_mut() {
        *x = (*x * expansion) + 1e-4 * rng.next_normal();
    }
}

/// The legacy pipeline's last step before the SGD, for any initialisation: each column
/// min-max scaled to `[0, 10]`.
pub fn rescale_columns(coords: &mut [f64], dim: usize) {
    for d in 0..dim {
        let (lo, hi) = coords
            .iter()
            .skip(d)
            .step_by(dim)
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &x| {
                (lo.min(x), hi.max(x))
            });
        let span = hi - lo;
        for x in coords.iter_mut().skip(d).step_by(dim) {
            *x = if span > 0.0 {
                10.0 * (*x - lo) / span
            } else {
                0.0
            };
        }
    }
}

/// `len` values uniform in `[−half, half]` (NumPy's `uniform(-half, half)`).
fn uniform(len: usize, half: f64, rng: &mut Rng) -> Vec<f64> {
    (0..len)
        .map(|_| (2.0 * rng.next_f64() - 1.0) * half)
        .collect()
}

/// Connected components, labelled as scipy's `connected_components` labels them: in
/// order of each component's lowest vertex.
pub fn connected_components(edges: &[(usize, usize, f64)], n: usize) -> (usize, Vec<usize>) {
    let mut adj = vec![Vec::new(); n];
    for &(i, j, _) in edges {
        adj[i].push(j);
        adj[j].push(i);
    }
    let mut labels = vec![usize::MAX; n];
    let mut count = 0;
    let mut stack = Vec::new();
    for start in 0..n {
        if labels[start] != usize::MAX {
            continue;
        }
        labels[start] = count;
        stack.push(start);
        while let Some(v) = stack.pop() {
            for &u in &adj[v] {
                if labels[u] == usize::MAX {
                    labels[u] = count;
                    stack.push(u);
                }
            }
        }
        count += 1;
    }
    (count, labels)
}

/// Eigenvectors `1..=dim` of the normalised Laplacian of a connected graph, row-major
/// `n × dim`, each with its largest-magnitude entry positive. `None` when the graph has
/// fewer than `dim + 1` vertices or the solver fails (umap-learn then uses noise).
pub fn laplacian_eigenvectors(
    edges: &[(usize, usize, f64)],
    n: usize,
    dim: usize,
) -> Option<Vec<f64>> {
    let k = dim + 1;
    if n < k {
        return None;
    }
    let mut degree = vec![0.0_f64; n];
    for &(i, j, w) in edges {
        degree[i] += w;
        degree[j] += w;
    }
    if degree.iter().any(|&d| d <= 0.0) {
        return None;
    }
    let inv_sqrt: Vec<f64> = degree.iter().map(|d| 1.0 / d.sqrt()).collect();
    let normalised: Vec<(usize, usize, f64)> = edges
        .iter()
        .map(|&(i, j, w)| (i, j, w * inv_sqrt[i] * inv_sqrt[j]))
        .collect();

    // Eigenpairs of A = D^-1/2 W D^-1/2, largest first (the smallest of L = I - A).
    let vectors: Vec<Vec<f64>> = if n <= DENSE_MAX {
        let mut a = vec![0.0; n * n];
        for &(i, j, w) in &normalised {
            a[i * n + j] += w;
            a[j * n + i] += w;
        }
        let (vals, vecs) = symmetric_eigen(&a, n);
        let order = descending(&vals);
        order
            .iter()
            .take(k)
            .map(|&c| (0..n).map(|i| vecs[i * n + c]).collect())
            .collect()
    } else {
        let op = |x: &[f64], y: &mut [f64]| {
            y.fill(0.0);
            for &(i, j, w) in &normalised {
                y[i] = w.mul_add(x[j], y[i]);
                y[j] = w.mul_add(x[i], y[j]);
            }
        };
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            clippy::cast_precision_loss,
            reason = "sqrt of a vertex count is small and non-negative"
        )]
        let sqrt_n = (n as f64).sqrt() as usize;
        let ncv = sqrt_n.clamp(20, MAX_NCV).max(2 * k + 1).min(n);
        largest_eigenpairs(&op, n, k, ncv, &vec![1.0; n], 5 * n)?.1
    };

    let mut flat = vec![0.0; n * dim];
    for (d, v) in vectors.iter().skip(1).enumerate() {
        let sign = sign_of_largest(v);
        for i in 0..n {
            flat[i * dim + d] = sign * v[i];
        }
    }
    Some(flat)
}

/// `+1` or `−1`, the sign of the entry with the largest magnitude (the first one on a
/// tie), as scikit-learn's `_deterministic_vector_sign_flip`.
fn sign_of_largest(v: &[f64]) -> f64 {
    let mut best = 0.0_f64;
    let mut sign = 1.0;
    for &x in v {
        if x.abs() > best {
            best = x.abs();
            sign = if x < 0.0 { -1.0 } else { 1.0 };
        }
    }
    sign
}

/// Indices that sort `vals` in descending order (stable).
fn descending(vals: &[f64]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..vals.len()).collect();
    order.sort_by(|&a, &b| vals[b].total_cmp(&vals[a]));
    order
}

/// umap-learn's `multi_component_layout`: components are placed at the corners of a
/// cross (`±e_c`), or by a spectral embedding of their centroids when there are more
/// than `2·dim`; each is then laid out spectrally (or with noise, if small) within half
/// the distance to the nearest other component.
fn multi_component_layout(
    points: &[Vec<f64>],
    metric: Metric,
    edges: &[(usize, usize, f64)],
    labels: &[usize],
    count: usize,
    dim: usize,
    rng: &mut Rng,
) -> Vec<f64> {
    let n = labels.len();
    let meta: Vec<Vec<f64>> = if count > 2 * dim {
        component_layout(points, metric, labels, count, dim)
    } else {
        let half = count.div_ceil(2);
        (0..count)
            .map(|c| {
                let mut row = vec![0.0; dim];
                if c < half {
                    row[c] = 1.0;
                } else {
                    row[c - half] = -1.0;
                }
                row
            })
            .collect()
    };

    let mut local = vec![usize::MAX; n];
    let mut members: Vec<Vec<usize>> = vec![Vec::new(); count];
    for (i, &c) in labels.iter().enumerate() {
        local[i] = members[c].len();
        members[c].push(i);
    }
    let mut sub_edges: Vec<Vec<(usize, usize, f64)>> = vec![Vec::new(); count];
    for &(i, j, w) in edges {
        sub_edges[labels[i]].push((local[i], local[j], w));
    }

    let mut result = vec![0.0; n * dim];
    for c in 0..count {
        let data_range = meta
            .iter()
            .map(|m| Metric::Euclidean.distance(&meta[c], m))
            .filter(|&d| d > 0.0)
            .fold(f64::INFINITY, f64::min);
        let data_range = if data_range.is_finite() {
            data_range / 2.0
        } else {
            1.0
        };
        let size = members[c].len();
        let layout = if size < 2 * dim || size <= dim + 1 {
            uniform(size * dim, data_range, rng)
        } else {
            let mut emb = laplacian_eigenvectors(&sub_edges[c], size, dim)
                .unwrap_or_else(|| uniform(size * dim, 10.0, rng));
            let max_abs = emb.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
            let expansion = if max_abs > 0.0 {
                data_range / max_abs
            } else {
                1.0
            };
            for x in &mut emb {
                *x *= expansion;
            }
            emb
        };
        for (li, &i) in members[c].iter().enumerate() {
            for d in 0..dim {
                result[i * dim + d] = layout[li * dim + d] + meta[c][d];
            }
        }
    }
    result
}

/// umap-learn's `component_layout`: scikit-learn's `SpectralEmbedding` of the component
/// centroids under the affinity `exp(−d²)`, divided by its largest entry.
fn component_layout(
    points: &[Vec<f64>],
    metric: Metric,
    labels: &[usize],
    count: usize,
    dim: usize,
) -> Vec<Vec<f64>> {
    let n_features = points.first().map_or(0, Vec::len);
    let mut centroids = vec![vec![0.0; n_features]; count];
    let mut sizes = vec![0usize; count];
    for (p, &c) in points.iter().zip(labels) {
        sizes[c] += 1;
        for (s, x) in centroids[c].iter_mut().zip(p) {
            *s += x;
        }
    }
    for (centroid, &size) in centroids.iter_mut().zip(&sizes) {
        #[allow(
            clippy::cast_precision_loss,
            reason = "component sizes stay far below 2^52"
        )]
        let size = size as f64;
        for s in centroid.iter_mut() {
            *s /= size;
        }
    }

    // scikit-learn's spectral_embedding(norm_laplacian=True, drop_first=True): the
    // Laplacian ignores the affinity's diagonal; eigenvectors are divided by
    // sqrt(degree), sign-flipped, and the first is dropped.
    let mut affinity = vec![0.0; count * count];
    for a in 0..count {
        for b in (a + 1)..count {
            let d = metric.distance(&centroids[a], &centroids[b]);
            let w = (-d * d).exp();
            affinity[a * count + b] = w;
            affinity[b * count + a] = w;
        }
    }
    let dd: Vec<f64> = (0..count)
        .map(|a| {
            affinity[a * count..(a + 1) * count]
                .iter()
                .sum::<f64>()
                .sqrt()
        })
        .collect();
    let mut lap = vec![0.0; count * count];
    for a in 0..count {
        for b in 0..count {
            lap[a * count + b] = if a == b {
                1.0
            } else if dd[a] > 0.0 && dd[b] > 0.0 {
                -affinity[a * count + b] / (dd[a] * dd[b])
            } else {
                0.0
            };
        }
    }
    let (vals, vecs) = symmetric_eigen(&lap, count);
    let mut order: Vec<usize> = (0..count).collect();
    order.sort_by(|&a, &b| vals[a].total_cmp(&vals[b]));

    let mut meta = vec![vec![0.0; dim]; count];
    for (d, &col) in order.iter().take(dim + 1).enumerate().skip(1) {
        let v: Vec<f64> = (0..count)
            .map(|a| {
                if dd[a] > 0.0 {
                    vecs[a * count + col] / dd[a]
                } else {
                    0.0
                }
            })
            .collect();
        let sign = sign_of_largest(&v);
        for (row, x) in meta.iter_mut().zip(&v) {
            row[d - 1] = sign * x;
        }
    }
    let max = meta
        .iter()
        .flatten()
        .fold(f64::NEG_INFINITY, |m, &x| m.max(x));
    if max.is_finite() && max != 0.0 {
        for x in meta.iter_mut().flatten() {
            *x /= max;
        }
    }
    meta
}

/// All eigenpairs of the symmetric row-major `n × n` matrix `a`, by cyclic Jacobi.
/// Returns the eigenvalues (unsorted) and the eigenvectors as the columns of a
/// row-major `n × n` matrix.
pub fn symmetric_eigen(a: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a = a.to_vec();
    let mut v = vec![0.0; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    let scale: f64 = a.iter().map(|x| x * x).sum::<f64>();
    for _sweep in 0..100 {
        let off: f64 = (0..n)
            .flat_map(|p| ((p + 1)..n).map(move |q| (p, q)))
            .map(|(p, q)| a[p * n + q] * a[p * n + q])
            .sum();
        if off <= f64::EPSILON * f64::EPSILON * scale || off == 0.0 {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                if apq == 0.0 {
                    continue;
                }
                let theta = (a[q * n + q] - a[p * n + p]) / (2.0 * apq);
                let t = theta.signum() / (theta.abs() + theta.hypot(1.0));
                let c = 1.0 / t.hypot(1.0);
                let s = t * c;
                for k in 0..n {
                    let (akp, akq) = (a[k * n + p], a[k * n + q]);
                    a[k * n + p] = c * akp - s * akq;
                    a[k * n + q] = s * akp + c * akq;
                }
                for k in 0..n {
                    let (apk, aqk) = (a[p * n + k], a[q * n + k]);
                    a[p * n + k] = c * apk - s * aqk;
                    a[q * n + k] = s * apk + c * aqk;
                }
                for k in 0..n {
                    let (vkp, vkq) = (v[k * n + p], v[k * n + q]);
                    v[k * n + p] = c * vkp - s * vkq;
                    v[k * n + q] = s * vkp + c * vkq;
                }
            }
        }
    }
    ((0..n).map(|i| a[i * n + i]).collect(), v)
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

/// Subtracts from `v` its projection on each (unit, orthogonal) vector of the sets,
/// twice for stability, adding the first-set coefficients to `coeffs`.
fn project_out(v: &mut [f64], basis: &[Vec<f64>], locked: &[Vec<f64>], coeffs: &mut [f64]) {
    for _pass in 0..2 {
        for b in locked {
            let c = dot(b, v);
            v.iter_mut().zip(b).for_each(|(x, y)| *x -= c * y);
        }
        for (i, b) in basis.iter().enumerate() {
            let c = dot(b, v);
            if let Some(slot) = coeffs.get_mut(i) {
                *slot += c;
            }
            v.iter_mut().zip(b).for_each(|(x, y)| *x -= c * y);
        }
    }
}

/// The `k` largest eigenpairs of the symmetric operator `op` on `R^n`, in descending
/// order with unit eigenvectors, or `None` if the solve does not converge to
/// `ACCEPT_TOL` within `max_restarts`. See [`lanczos`] for the method.
///
/// A single-vector Krylov method sees one direction of each eigenspace, and nothing of
/// an eigenvector orthogonal to `v0` (on a symmetric graph, `ones` is orthogonal to
/// every antisymmetric eigenvector). So the result is checked: a second solve, on the
/// operator with the found eigenvectors projected out and from a random start, looks for
/// an eigenvalue above the `k`-th, which then replaces it. On graphs without such
/// symmetry or repeated eigenvalues (fuzzy graphs of real data) nothing changes.
pub fn largest_eigenpairs(
    op: &dyn Fn(&[f64], &mut [f64]),
    n: usize,
    k: usize,
    ncv: usize,
    v0: &[f64],
    max_restarts: usize,
) -> Option<(Vec<f64>, Vec<Vec<f64>>)> {
    let (mut vals, mut vecs) = lanczos(op, n, k, ncv, v0, &[], max_restarts)?;
    let mut fresh = Rng::new(0xdef1_a7e5_2005);
    for _swap in 0..k {
        let start: Vec<f64> = (0..n).map(|_| fresh.next_f64() - 0.5).collect();
        let Some((above, x)) = lanczos(op, n, 1, ncv, &start, &vecs, max_restarts) else {
            break;
        };
        let kth = vals[k - 1];
        if above[0] <= kth + TOL.sqrt() * kth.abs().max(1.0) {
            break;
        }
        let pos = vals.iter().position(|&v| v < above[0]).unwrap_or(k - 1);
        vals.insert(pos, above[0]);
        vecs.insert(pos, x.into_iter().next()?);
        vals.truncate(k);
        vecs.truncate(k);
    }
    Some((vals, vecs))
}

/// The `k` largest eigenpairs of `op` restricted to the complement of the orthonormal
/// `locked` vectors, by thick-restart Lanczos (Wu & Simon, 2000) with a basis of `ncv`
/// vectors and full Gram–Schmidt reorthogonalisation, started from `v0`.
#[allow(
    clippy::many_single_char_names,
    reason = "textbook Lanczos notation (V, H, Y, theta)"
)]
fn lanczos(
    op: &dyn Fn(&[f64], &mut [f64]),
    n: usize,
    k: usize,
    ncv: usize,
    v0: &[f64],
    locked: &[Vec<f64>],
    max_restarts: usize,
) -> Option<(Vec<f64>, Vec<Vec<f64>>)> {
    let m = ncv.min(n.saturating_sub(locked.len()));
    if k == 0 || k >= m {
        return None;
    }
    // Vectors for an invariant-subspace restart come from a fixed generator, so the
    // result depends only on the operator and v0.
    let mut fresh = Rng::new(0x5eed_1a2c_2005);
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(m + 1);
    let mut start = v0.to_vec();
    project_out(&mut start, &[], locked, &mut []);
    let s = norm(&start);
    if s == 0.0 {
        return None;
    }
    start.iter_mut().for_each(|x| *x /= s);
    basis.push(start);

    // h holds V^T A V for the current basis (symmetric, m × m).
    let mut h = vec![0.0; m * m];
    let mut kept = 0;
    let mut w = vec![0.0; n];
    for restart in 0..max_restarts.max(1) {
        let mut beta = 0.0;
        for j in kept..m {
            op(&basis[j], &mut w);
            let mut coeffs = vec![0.0; j + 1];
            project_out(&mut w, &basis[..=j], locked, &mut coeffs);
            for (i, &c) in coeffs.iter().enumerate() {
                h[i * m + j] = c;
                h[j * m + i] = c;
            }
            beta = norm(&w);
            if j + 1 == m {
                break;
            }
            let next = if beta > 1e-12 {
                w.iter().map(|x| x / beta).collect()
            } else {
                // Invariant subspace: continue from a random vector orthogonal to it.
                let mut r: Vec<f64> = (0..n).map(|_| fresh.next_f64() - 0.5).collect();
                project_out(&mut r, &basis, locked, &mut []);
                let rn = norm(&r);
                if rn == 0.0 {
                    return None;
                }
                r.iter().map(|x| x / rn).collect()
            };
            basis.truncate(j + 1);
            basis.push(next);
        }

        // Ritz pairs of the projected matrix, largest first.
        let (theta, y) = symmetric_eigen(&h, m);
        let order = descending(&theta);
        let residual = |c: usize| (beta * y[(m - 1) * m + c]).abs();
        let converged = |c: usize, tol: f64| residual(c) <= tol * theta[c].abs().max(1e-8);
        let ritz = |c: usize| -> Vec<f64> {
            let mut x = vec![0.0; n];
            for (i, b) in basis.iter().enumerate().take(m) {
                let coef = y[i * m + c];
                for (xv, bv) in x.iter_mut().zip(b) {
                    *xv = coef.mul_add(*bv, *xv);
                }
            }
            x
        };
        let last = restart + 1 == max_restarts.max(1);
        let done = order.iter().take(k).all(|&c| converged(c, TOL));
        if done || last {
            // Out of restarts: accept at scipy's own tolerance, else fail as eigsh does.
            if !done && !order.iter().take(k).all(|&c| converged(c, ACCEPT_TOL)) {
                return None;
            }
            let vals = order.iter().take(k).map(|&c| theta[c]).collect();
            let vecs = order.iter().take(k).map(|&c| ritz(c)).collect();
            return Some((vals, vecs));
        }

        // Thick restart: keep the leading Ritz vectors, then the residual direction.
        kept = (k + (m - k) / 2).min(m - 1);
        let residual_vec: Vec<f64> = w.iter().map(|x| x / beta).collect();
        let new_basis: Vec<Vec<f64>> = order.iter().take(kept).map(|&c| ritz(c)).collect();
        h.fill(0.0);
        for (i, &c) in order.iter().take(kept).enumerate() {
            h[i * m + i] = theta[c];
        }
        basis = new_basis;
        basis.push(residual_vec);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid_edges(side: usize) -> Vec<(usize, usize, f64)> {
        let mut edges = Vec::new();
        for r in 0..side {
            for c in 0..side {
                let i = r * side + c;
                if c + 1 < side {
                    edges.push((i, i + 1, 1.0));
                }
                if r + 1 < side {
                    edges.push((i, i + side, 1.0 + 0.1 * (i % 3) as f64));
                }
            }
        }
        edges
    }

    /// Dense eigenvalues of `D^-1/2 W D^-1/2`, descending.
    fn dense_spectrum(edges: &[(usize, usize, f64)], n: usize) -> Vec<f64> {
        let mut deg = vec![0.0; n];
        for &(i, j, w) in edges {
            deg[i] += w;
            deg[j] += w;
        }
        let mut a = vec![0.0; n * n];
        for &(i, j, w) in edges {
            let x = w / (deg[i] * deg[j]).sqrt();
            a[i * n + j] = x;
            a[j * n + i] = x;
        }
        let (mut vals, _) = symmetric_eigen(&a, n);
        vals.sort_by(|a, b| b.total_cmp(a));
        vals
    }

    fn matvec(edges: &[(usize, usize, f64)], n: usize) -> impl Fn(&[f64], &mut [f64]) {
        let mut deg = vec![0.0; n];
        for &(i, j, w) in edges {
            deg[i] += w;
            deg[j] += w;
        }
        let norm: Vec<_> = edges
            .iter()
            .map(|&(i, j, w)| (i, j, w / (deg[i] * deg[j]).sqrt()))
            .collect();
        move |x: &[f64], y: &mut [f64]| {
            y.fill(0.0);
            for &(i, j, w) in &norm {
                y[i] += w * x[j];
                y[j] += w * x[i];
            }
        }
    }

    #[test]
    fn lanczos_matches_the_dense_solver() {
        // A 10 x 10 grid (100 vertices) with uneven weights, so the spectrum is simple.
        let side = 10;
        let edges = grid_edges(side);
        let n = side * side;
        let dense = dense_spectrum(&edges, n);
        let op = matvec(&edges, n);
        let (vals, vecs) = largest_eigenpairs(&op, n, 6, 20, &vec![1.0; n], 500).unwrap();
        for (c, (v, d)) in vals.iter().zip(&dense).enumerate() {
            assert!(
                (v - d).abs() < 1e-9,
                "eigenvalue {c}: lanczos {v}, dense {d}"
            );
            let mut av = vec![0.0; n];
            op(&vecs[c], &mut av);
            let r: f64 = av
                .iter()
                .zip(&vecs[c])
                .map(|(a, x)| (a - v * x).powi(2))
                .sum::<f64>()
                .sqrt();
            assert!(r < 1e-8, "eigenvector {c} residual {r}");
            assert!((norm(&vecs[c]) - 1.0).abs() < 1e-10);
        }
        // The leading one is the trivial eigenvector, sqrt(degree), eigenvalue 1.
        assert!((vals[0] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn lanczos_restarts_from_an_invariant_start() {
        // On a regular graph (a ring) the ones vector is the trivial eigenvector, so the
        // Krylov space from v0 = ones is invariant at once and the solver must restart.
        let n = 60;
        let edges: Vec<_> = (0..n)
            .map(|i| (i.min((i + 1) % n), i.max((i + 1) % n), 1.0))
            .collect();
        let op = matvec(&edges, n);
        let (vals, _) = largest_eigenpairs(&op, n, 3, 20, &vec![1.0; n], 500).unwrap();
        let expected = [1.0, (std::f64::consts::TAU / 60.0).cos()];
        assert!((vals[0] - expected[0]).abs() < 1e-10);
        // cos(2pi/60) is a double eigenvalue.
        assert!((vals[1] - expected[1]).abs() < 1e-9 && (vals[2] - expected[1]).abs() < 1e-9);
    }

    #[test]
    fn lanczos_finds_eigenvectors_orthogonal_to_ones() {
        // A uniform 8 x 8 grid: ones is symmetric under its reflections, so v0 = ones has
        // no component on the antisymmetric eigenvectors, and the Fiedler value is double.
        let side = 8;
        let n = side * side;
        let mut edges = Vec::new();
        for r in 0..side {
            for c in 0..side {
                let i = r * side + c;
                if c + 1 < side {
                    edges.push((i, i + 1, 1.0));
                }
                if r + 1 < side {
                    edges.push((i, i + side, 1.0));
                }
            }
        }
        let dense = dense_spectrum(&edges, n);
        let op = matvec(&edges, n);
        let (vals, _) = largest_eigenpairs(&op, n, 6, 20, &vec![1.0; n], 500).unwrap();
        for (c, (v, d)) in vals.iter().zip(&dense).enumerate() {
            assert!(
                (v - d).abs() < 1e-8,
                "eigenvalue {c}: lanczos {v}, dense {d}"
            );
        }
    }

    #[test]
    fn laplacian_eigenvectors_take_the_smallest_nontrivial_ones() {
        let side = 10;
        let edges = grid_edges(side);
        let n = side * side;
        let flat = laplacian_eigenvectors(&edges, n, 2).unwrap();
        let op = matvec(&edges, n);
        let dense = dense_spectrum(&edges, n);
        for d in 0..2 {
            let x: Vec<f64> = (0..n).map(|i| flat[i * 2 + d]).collect();
            let mut ax = vec![0.0; n];
            op(&x, &mut ax);
            let rayleigh = dot(&x, &ax) / dot(&x, &x);
            assert!(
                (rayleigh - dense[d + 1]).abs() < 1e-9,
                "dim {d}: {rayleigh}"
            );
            assert!(sign_of_largest(&x) > 0.0);
        }
    }

    #[test]
    fn components_are_laid_out_apart() {
        // Two separate 6 x 6 grids: each is placed around +e0 or -e0.
        let side = 6;
        let one = grid_edges(side);
        let m = side * side;
        let mut edges = one.clone();
        edges.extend(one.iter().map(|&(i, j, w)| (i + m, j + m, w)));
        let points: Vec<Vec<f64>> = (0..2 * m).map(|i| vec![(i / m) as f64, 0.0]).collect();
        let (count, labels) = connected_components(&edges, 2 * m);
        assert_eq!(count, 2);
        assert!(labels[..m].iter().all(|&l| l == 0) && labels[m..].iter().all(|&l| l == 1));
        let flat = spectral_layout(
            &points,
            Metric::Euclidean,
            &edges,
            2 * m,
            2,
            &mut Rng::new(1),
        );
        for i in 0..2 * m {
            let centre = if i < m { 1.0 } else { -1.0 };
            assert!(
                (flat[i * 2] - centre).abs() <= 1.0 + 1e-12,
                "point {i}: {}",
                flat[i * 2]
            );
            assert!(flat[i * 2 + 1].abs() <= 1.0 + 1e-12);
        }
    }

    #[test]
    fn many_components_use_their_centroids() {
        // Eleven isolated pairs, more than 2 * dim components with dim = 2: placed by a
        // spectral embedding of their centroids, every coordinate within the unit box.
        let count = 11;
        let edges: Vec<_> = (0..count).map(|c| (2 * c, 2 * c + 1, 1.0)).collect();
        let points: Vec<Vec<f64>> = (0..2 * count)
            .map(|i| vec![(i / 2) as f64, ((i / 2) as f64).sin()])
            .collect();
        let meta = component_layout(
            &points,
            Metric::Euclidean,
            &connected_components(&edges, 2 * count).1,
            count,
            2,
        );
        let max = meta
            .iter()
            .flatten()
            .fold(f64::NEG_INFINITY, |m, &x| m.max(x));
        assert!((max - 1.0).abs() < 1e-12);
        let flat = spectral_layout(
            &points,
            Metric::Euclidean,
            &edges,
            2 * count,
            2,
            &mut Rng::new(3),
        );
        assert!(flat.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn scaling_matches_umap_learn() {
        let mut coords = vec![0.5, -2.0, 1.0, 0.25];
        noisy_scale(&mut coords, &mut Rng::new(9));
        assert!((coords[1] + 10.0).abs() < 1e-3 && (coords[0] - 2.5).abs() < 1e-3);
        rescale_columns(&mut coords, 2);
        assert_eq!(coords[1].min(coords[3]), 0.0);
        assert!((coords[1].max(coords[3]) - 10.0).abs() < 1e-12);
        assert!((coords[0].max(coords[2]) - 10.0).abs() < 1e-12);
    }

    #[test]
    fn jacobi_diagonalises() {
        let a = [4.0, 1.0, 2.0, 1.0, 3.0, 0.5, 2.0, 0.5, 1.0];
        let (vals, vecs) = symmetric_eigen(&a, 3);
        for c in 0..3 {
            for i in 0..3 {
                let av: f64 = (0..3).map(|j| a[i * 3 + j] * vecs[j * 3 + c]).sum();
                assert!((av - vals[c] * vecs[i * 3 + c]).abs() < 1e-12);
            }
        }
        let trace: f64 = vals.iter().sum();
        assert!((trace - 8.0).abs() < 1e-12);
    }
}
