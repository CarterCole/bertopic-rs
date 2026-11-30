//! Parity of the reducers with the Python references in `fixtures/`.
//!
//! UMAP is not bit-reproducible across implementations, so these tests check
//! structure: neighbourhoods, trustworthiness, determinism and transform. PCA is
//! deterministic and is compared coordinate by coordinate with scikit-learn. The HDBSCAN
//! check on the UMAP output is run from Python; see `write_umap_output_for_hdbscan_check`.
//!
//! References: `shared/embeddings.json` (240 documents, all-MiniLM-L6-v2),
//! `shared/pipeline.json` (umap-learn 0.6.0 `reduced`), `shared/vocab_embeddings.json`,
//! and `bertopic-reduce/` (written by `pyref/bertopic-reduce.py`).

mod common;

use std::path::PathBuf;
use std::time::Instant;

use bertopic::dimensionality::{Identity, Pca, Umap};
use bertopic::{Error, Matrix, Reducer};
use common::{load_fixture, load_matrix_fixture};
use serde_json::Value;

const K: usize = 15;
const SEED: u64 = 42;

// Floors, set a little below the measured values (see the crate docs).
const MIN_NEIGHBOUR_OVERLAP: f64 = 0.85;
const MIN_TRUSTWORTHINESS: f64 = 0.90;
const MIN_TRANSFORM_OVERLAP: f64 = 0.42;
const MIN_TRAINING_SELF_NEAREST: f64 = 0.95;
const MIN_TRAINING_SUBSET_SELF_NEAREST: f64 = 0.65;

fn docs() -> Matrix {
    load_matrix_fixture("shared/embeddings.json", "embeddings").unwrap()
}

fn words() -> Matrix {
    load_matrix_fixture("shared/vocab_embeddings.json", "embeddings").unwrap()
}

fn py_reduced() -> Matrix {
    load_matrix_fixture("shared/pipeline.json", "reduced").unwrap()
}

fn umap_transform_fixture() -> Value {
    load_fixture("bertopic-reduce/umap_transform.json").unwrap()
}

fn held_out_indices() -> Vec<usize> {
    umap_transform_fixture()["held_out_indices"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as usize)
        .collect()
}

fn py_transform() -> Matrix {
    load_matrix_fixture("bertopic-reduce/umap_transform.json", "transform").unwrap()
}

fn sq_euclidean(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| {
            let d = f64::from(*x) - f64::from(*y);
            d * d
        })
        .sum()
}

fn cosine_distance(a: &[f32], b: &[f32]) -> f64 {
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (x, y) in a.iter().zip(b) {
        let (x, y) = (f64::from(*x), f64::from(*y));
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    1.0 - dot / (na.sqrt() * nb.sqrt())
}

/// Row indices of `rows` ordered by distance from `q` (nearest first, ties by index),
/// without `skip`.
fn order_by_distance(
    q: &[f32],
    rows: &Matrix,
    dist: fn(&[f32], &[f32]) -> f64,
    skip: Option<usize>,
) -> Vec<usize> {
    let d: Vec<f64> = rows.iter_rows().map(|r| dist(q, r)).collect();
    let mut idx: Vec<usize> = (0..rows.rows()).filter(|&j| Some(j) != skip).collect();
    idx.sort_by(|&a, &b| d[a].total_cmp(&d[b]).then(a.cmp(&b)));
    idx
}

/// Each row's `k` nearest other rows.
fn neighbours(m: &Matrix, k: usize, dist: fn(&[f32], &[f32]) -> f64) -> Vec<Vec<usize>> {
    (0..m.rows())
        .map(|i| {
            let mut o = order_by_distance(m.row(i), m, dist, Some(i));
            o.truncate(k);
            o
        })
        .collect()
}

/// Mean over rows of the fraction of `a`'s neighbours that `b` also has.
fn overlap(a: &[Vec<usize>], b: &[Vec<usize>]) -> f64 {
    let total: f64 = a
        .iter()
        .zip(b)
        .map(|(x, y)| x.iter().filter(|j| y.contains(j)).count() as f64 / x.len().max(1) as f64)
        .sum();
    total / a.len() as f64
}

/// Trustworthiness of `low` as an embedding of `high` (Venna and Kaski), as
/// `sklearn.manifold.trustworthiness` computes it: the high-dimensional metric is
/// cosine distance, the low-dimensional one Euclidean.
fn trustworthiness(high: &Matrix, low: &Matrix, k: usize) -> f64 {
    let n = high.rows();
    assert!(2 * k < n, "trustworthiness needs k < n / 2");
    let high_rank: Vec<Vec<usize>> = (0..n)
        .map(|i| {
            let order = order_by_distance(high.row(i), high, cosine_distance, Some(i));
            let mut rank = vec![0usize; n];
            for (pos, &j) in order.iter().enumerate() {
                rank[j] = pos + 1;
            }
            rank
        })
        .collect();
    let low_nn = neighbours(low, k, sq_euclidean);
    let mut penalty = 0.0f64;
    for (i, nn) in low_nn.iter().enumerate() {
        for &j in nn {
            let r = high_rank[i][j];
            if r > k {
                penalty += (r - k) as f64;
            }
        }
    }
    let (n, k) = (n as f64, k as f64);
    1.0 - 2.0 * penalty / (n * k * (2.0 * n - 3.0 * k - 1.0))
}

fn fit_umap(x: &Matrix) -> Matrix {
    Umap::new(SEED).fit_transform(x).unwrap()
}

#[test]
fn umap_reduces_to_five_finite_dimensions() {
    let y = fit_umap(&docs());
    assert_eq!((y.rows(), y.cols()), (240, 5));
    assert!(y.data().iter().all(|v| v.is_finite()));
}

#[test]
fn fifteen_nearest_neighbours_overlap_umap_learn() {
    let y = fit_umap(&docs());
    let ours = neighbours(&y, K, sq_euclidean);
    let theirs = neighbours(&py_reduced(), K, sq_euclidean);
    let ov = overlap(&ours, &theirs);
    let input = neighbours(&docs(), K, cosine_distance);
    println!(
        "15-NN overlap with umap-learn: {ov:.4}; with the input cosine neighbours: rust {:.4}, umap-learn {:.4}",
        overlap(&ours, &input),
        overlap(&theirs, &input)
    );
    assert!(ov >= MIN_NEIGHBOUR_OVERLAP, "overlap {ov}");
}

#[test]
fn trustworthiness_matches_sklearn_and_the_output_is_faithful() {
    let x = docs();
    let scores: Value = load_fixture("bertopic-reduce/trustworthiness.json").unwrap();
    // Check the score against sklearn's on the same reference embeddings first.
    let t_py = trustworthiness(&x, &py_reduced(), K);
    assert!(
        (t_py - scores["umap_pipeline"].as_f64().unwrap()).abs() < 1e-4,
        "umap-learn {t_py}"
    );
    let pca_docs = load_matrix_fixture("bertopic-reduce/pca.json", "transform_documents").unwrap();
    let t_pca = trustworthiness(&x, &pca_docs, K);
    assert!(
        (t_pca - scores["pca"].as_f64().unwrap()).abs() < 1e-4,
        "pca {t_pca}"
    );

    let t = trustworthiness(&x, &fit_umap(&x), K);
    println!(
        "trustworthiness (k={K}, cosine): rust {t:.4}; umap-learn {t_py:.4}; PCA(5) {t_pca:.4}"
    );
    assert!(t >= MIN_TRUSTWORTHINESS, "trustworthiness {t}");
}

#[test]
fn fixed_seed_gives_identical_embeddings_and_transforms() {
    let x = docs();
    let w = words().select_rows(&held_out_indices());
    let mut a = Umap::new(SEED);
    let mut b = Umap::new(SEED);
    let ya = a.fit_transform(&x).unwrap();
    let yb = b.fit_transform(&x).unwrap();
    assert_eq!(ya, yb, "same seed must give bit-identical embeddings");
    assert_eq!(a.transform(&w).unwrap(), b.transform(&w).unwrap());
    let other = Umap::new(SEED + 1).fit_transform(&x).unwrap();
    assert_ne!(ya, other, "a different seed should change the embedding");
}

#[test]
fn transform_places_held_out_words_near_their_neighbours() {
    let x = docs();
    let w = words().select_rows(&held_out_indices());
    let mut u = Umap::new(SEED);
    let fitted = u.fit_transform(&x).unwrap();
    let t = u.transform(&w).unwrap();
    assert_eq!((t.rows(), t.cols()), (100, 5));
    assert!(t.data().iter().all(|v| v.is_finite()));
    assert_eq!(t, u.transform(&w).unwrap(), "transform must be repeatable");

    // Structure: each held-out word's 15 nearest training documents in the input space
    // (cosine), against its 15 nearest fitted points in the output space (Euclidean).
    let input_nn: Vec<Vec<usize>> = (0..w.rows())
        .map(|i| {
            order_by_distance(w.row(i), &x, cosine_distance, None)
                .into_iter()
                .take(K)
                .collect()
        })
        .collect();
    let output_nn = |emb: &Matrix, q: &Matrix| -> Vec<Vec<usize>> {
        (0..q.rows())
            .map(|i| {
                order_by_distance(q.row(i), emb, sq_euclidean, None)
                    .into_iter()
                    .take(K)
                    .collect()
            })
            .collect()
    };
    let ours = overlap(&output_nn(&fitted, &t), &input_nn);
    let theirs = overlap(&output_nn(&py_reduced(), &py_transform()), &input_nn);
    println!(
        "transform: 15-NN overlap with input neighbours: rust {ours:.4}; umap-learn {theirs:.4}; chance {:.4}",
        K as f64 / x.rows() as f64
    );
    assert!(ours >= MIN_TRANSFORM_OVERLAP, "transform overlap {ours}");
}

#[test]
fn transform_of_training_documents_lands_on_their_fitted_positions() {
    let x = docs();
    let mut u = Umap::new(SEED);
    let fitted = u.fit_transform(&x).unwrap();
    let t = u.transform(&x).unwrap();
    // Each document's transform should be nearest its own fitted point.
    let hits = (0..x.rows())
        .filter(|&i| order_by_distance(t.row(i), &fitted, sq_euclidean, None)[0] == i)
        .count();
    let ours = hits as f64 / x.rows() as f64;
    let theirs = umap_transform_fixture()["training_own_nearest_fraction"]
        .as_f64()
        .unwrap();
    println!(
        "transform of the 240 training documents, nearest fitted point is their own: rust {ours:.4}; umap-learn {theirs:.4}"
    );
    assert!(
        ours >= MIN_TRAINING_SELF_NEAREST,
        "self-nearest fraction {ours}"
    );
}

#[test]
fn transform_of_a_training_subset_places_points_near_their_fit() {
    // All but the last document: umap-learn's shortcut for an input equal to the training
    // data does not apply, so this measures the placement itself.
    let x = docs();
    let subset = x.select_rows(&(0..x.rows() - 1).collect::<Vec<_>>());
    let mut u = Umap::new(SEED);
    let fitted = u.fit_transform(&x).unwrap();
    let t = u.transform(&subset).unwrap();
    let hits = (0..subset.rows())
        .filter(|&i| order_by_distance(t.row(i), &fitted, sq_euclidean, None)[0] == i)
        .count();
    let ours = hits as f64 / subset.rows() as f64;
    let theirs = umap_transform_fixture()["training_subset_self_nearest_fraction"]
        .as_f64()
        .unwrap();
    println!(
        "transform of 239 training documents (no shortcut): nearest fitted point is their own: rust {ours:.4}; umap-learn {theirs:.4}"
    );
    assert!(
        ours >= MIN_TRAINING_SUBSET_SELF_NEAREST,
        "subset self-nearest fraction {ours}"
    );
}

#[test]
fn pca_matches_scikit_learn() {
    let x = docs();
    let mut p = Pca::new(5);
    let z = p.fit_transform(&x).unwrap();

    let components = load_matrix_fixture("bertopic-reduce/pca.json", "components").unwrap();
    let ours = p.components().unwrap();
    for (k, row) in ours.iter().enumerate() {
        for (j, &v) in row.iter().enumerate() {
            assert!(
                (v - f64::from(components.row(k)[j])).abs() < 1e-4,
                "component {k}, feature {j}"
            );
        }
    }
    let fixture: Value = load_fixture("bertopic-reduce/pca.json").unwrap();
    let ev: Vec<f64> = fixture["explained_variance"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    for (a, b) in p.explained_variance().unwrap().iter().zip(&ev) {
        assert!(
            (a - b).abs() <= 1e-6 * b.abs(),
            "explained variance {a} vs {b}"
        );
    }
    let mean: Vec<f64> = fixture["mean"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    for (a, b) in p.mean().unwrap().iter().zip(&mean) {
        assert!((a - b).abs() < 1e-6, "mean {a} vs {b}");
    }

    let want = load_matrix_fixture("bertopic-reduce/pca.json", "transform_documents").unwrap();
    assert_eq!((z.rows(), z.cols()), (want.rows(), want.cols()));
    let worst = z
        .data()
        .iter()
        .zip(want.data())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!("PCA transform of the documents: largest difference from sklearn {worst:.2e}");
    assert!(
        worst < 1e-3,
        "PCA transform differs from sklearn by {worst}"
    );

    let held = words().select_rows(&held_out_indices());
    let zw = p.transform(&held).unwrap();
    let want_w = load_matrix_fixture("bertopic-reduce/pca.json", "transform_held_out").unwrap();
    let worst_w = zw
        .data()
        .iter()
        .zip(want_w.data())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!("PCA transform of the held-out words: largest difference from sklearn {worst_w:.2e}");
    assert!(
        worst_w < 1e-3,
        "PCA transform of held-out words differs from sklearn by {worst_w}"
    );
}

#[test]
fn identity_returns_the_embeddings_unchanged() {
    let x = docs();
    let mut i = Identity;
    assert_eq!(i.fit_transform(&x).unwrap(), x);
    assert_eq!(i.transform(&x).unwrap(), x);
}

#[test]
fn umap_rejects_bad_input_and_unfitted_transform() {
    let x = docs();
    assert!(matches!(
        Umap::new(SEED).transform(&x),
        Err(Error::NotFitted("Umap"))
    ));
    // 15 neighbours need more than 3 rows.
    let tiny = x.select_rows(&[0, 1, 2]);
    assert!(matches!(
        Umap::new(SEED).fit_transform(&tiny),
        Err(Error::Param(_))
    ));
    // Non-finite values are rejected rather than producing NaN coordinates.
    let mut nan = x.clone();
    nan.row_mut(0)[0] = f32::NAN;
    assert!(matches!(
        Umap::new(SEED).fit_transform(&nan),
        Err(Error::Other(_))
    ));
    // Transform after fitting with a different width is a shape error.
    let mut fitted = Umap::new(SEED);
    fitted.fit_transform(&x).unwrap();
    assert!(matches!(
        fitted.transform(&Matrix::zeros(1, 3)),
        Err(Error::Shape(_))
    ));
}

/// Writes the 240-document UMAP output for seeds `BERTOPIC_REDUCE_SEEDS` (comma
/// separated, default `42`) to `target/tmp/umap_output_seed_<seed>.json` as `{rows, cols,
/// data}`, for the HDBSCAN check in Python:
///
///   BERTOPIC_REDUCE_SEEDS=42,1,2 cargo test -p bertopic-rs --test reduce_parity -- --ignored write_umap_output
///   .venv/bin/python pyref/bertopic-reduce.py --hdbscan-check target/tmp/umap_output_seed_42.json
#[test]
#[ignore = "writes the output for the HDBSCAN check"]
fn write_umap_output_for_hdbscan_check() {
    let seeds = std::env::var("BERTOPIC_REDUCE_SEEDS").unwrap_or_else(|_| "42".into());
    let x = docs();
    for seed in seeds.split(',').map(|s| s.trim().parse::<u64>().unwrap()) {
        let y = Umap::new(seed).fit_transform(&x).unwrap();
        let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("umap_output_seed_{seed}.json"));
        std::fs::write(&path, serde_json::to_string(&y).unwrap()).unwrap();
        println!("wrote {}", path.display());
    }
}

/// Timing for the 240 documents. Run with
/// `cargo test -p bertopic-rs --release --test reduce_parity -- --ignored --nocapture fit_time`.
#[test]
#[ignore = "timing only"]
fn fit_time_on_240_documents() {
    let x = docs();
    for run in 1..=3 {
        let t = Instant::now();
        fit_umap(&x);
        println!("UMAP fit on 240 documents, run {run}: {:?}", t.elapsed());
    }
    let t = Instant::now();
    Pca::new(5).fit_transform(&x).unwrap();
    println!("PCA(5) fit on 240 documents: {:?}", t.elapsed());
}
