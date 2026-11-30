//! The vendored rune-umap's graph and spectral initialisation against umap-learn 0.6.0's
//! on the 240 shared documents (`fixtures/bertopic-reduce/spectral.json`, written by
//! `pyref/bertopic-reduce-spectral.py`).
//!
//! The eigenvectors are compared up to sign and rotation: the principal angles between
//! the subspace our initial layout spans and the one umap-learn's spans (both centred,
//! since each column is min-max scaled), and column by column up to sign.

use std::collections::HashMap;

use super::rune_umap::{Metric, Umap};
use crate::Matrix;
use crate::test_support::{load_fixture, load_matrix_fixture};
use serde_json::Value;

const SEED: u64 = 42;

fn docs() -> Vec<Vec<f64>> {
    let m = load_matrix_fixture("shared/embeddings.json", "embeddings").unwrap();
    m.iter_rows()
        .map(|r| r.iter().map(|&v| f64::from(v)).collect())
        .collect()
}

fn fixture() -> Value {
    load_fixture("bertopic-reduce/spectral.json").unwrap()
}

fn umap() -> Umap {
    Umap::new()
        .n_neighbors(15)
        .n_components(5)
        .min_dist(0.0)
        .metric(Metric::Cosine)
        .random_seed(SEED)
}

fn columns(m: &Matrix) -> Vec<Vec<f64>> {
    (0..m.cols())
        .map(|c| m.iter_rows().map(|r| f64::from(r[c])).collect())
        .collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// An orthonormal basis (Gram–Schmidt, applied twice) of the centred columns.
fn centred_basis(cols: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let mut basis: Vec<Vec<f64>> = Vec::new();
    for c in cols {
        let mean = c.iter().sum::<f64>() / c.len() as f64;
        let mut v: Vec<f64> = c.iter().map(|x| x - mean).collect();
        for _ in 0..2 {
            for b in &basis {
                let p = dot(&v, b);
                v.iter_mut().zip(b).for_each(|(x, y)| *x -= p * y);
            }
        }
        let norm = dot(&v, &v).sqrt();
        basis.push(v.iter().map(|x| x / norm).collect());
    }
    basis
}

/// `sqrt(Σ sin² θᵢ)` over the principal angles θ between the two column spaces
/// (`dim − ‖QaᵀQb‖²_F`), which bounds the largest angle.
fn subspace_distance(a: &[Vec<f64>], b: &[Vec<f64>]) -> f64 {
    let (qa, qb) = (centred_basis(a), centred_basis(b));
    let overlap: f64 = qa
        .iter()
        .flat_map(|x| qb.iter().map(move |y| dot(x, y).powi(2)))
        .sum();
    (qa.len() as f64 - overlap).max(0.0).sqrt()
}

#[test]
fn graph_matches_umap_learn() {
    let f = fixture();
    let g = &f["graph"];
    let ints = |k: &str| -> Vec<usize> {
        g[k].as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as usize)
            .collect()
    };
    let weights: Vec<f64> = g["weights"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    let theirs: HashMap<(usize, usize), f64> = ints("rows")
        .into_iter()
        .zip(ints("cols"))
        .zip(weights)
        .collect();
    let ours = umap().try_graph(&docs()).unwrap();
    let mut max_diff = 0.0_f64;
    let mut missing = 0;
    for &(i, j, w) in &ours {
        match theirs.get(&(i, j)) {
            Some(t) => max_diff = max_diff.max((t - w).abs()),
            None => missing += 1,
        }
    }
    println!(
        "graph: ours {} edges, umap-learn {}, ours not in theirs {missing}, max |dw| {max_diff:.2e}",
        ours.len(),
        theirs.len()
    );
    assert_eq!(ours.len(), theirs.len());
    assert_eq!(missing, 0);
    assert!(max_diff < 1e-5, "max weight difference {max_diff}");
}

#[test]
fn spectral_initialisation_matches_scipy_up_to_sign_and_rotation() {
    let f = fixture();
    let theirs = columns(
        &load_matrix_fixture("bertopic-reduce/spectral.json", "initial_embedding").unwrap(),
    );
    let rows = umap().try_initial_layout(&docs()).unwrap();
    let ours: Vec<Vec<f64>> = (0..5)
        .map(|c| rows.iter().map(|r| r[c]).collect())
        .collect();

    let distance = subspace_distance(&ours, &theirs);
    // Column by column, up to sign: a flipped column min-max scales to 10 - x.
    let mut max_diff = 0.0_f64;
    for (o, t) in ours.iter().zip(&theirs) {
        let same: f64 = o
            .iter()
            .zip(t)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f64::max);
        let flipped: f64 = o
            .iter()
            .zip(t)
            .map(|(x, y)| (x - (10.0 - y)).abs())
            .fold(0.0, f64::max);
        max_diff = max_diff.max(same.min(flipped));
    }
    // For scale: scipy's eigsh at tol=1e-4 is itself this far from the exact eigenvectors.
    let scipy_error = f["principal_angles_eigsh_vs_dense"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .fold(0.0, f64::max);
    println!(
        "spectral init: subspace distance {distance:.2e} (scipy's largest angle from the exact \
         eigenvectors {scipy_error:.2e}); max per-column difference on [0, 10] {max_diff:.2e}"
    );
    // The layouts carry N(0, 1e-4) noise each, so they agree to about 1e-4, not better.
    assert!(distance < 1e-3, "subspace distance {distance}");
    assert!(max_diff < 1e-2, "max per-column difference {max_diff}");
}
