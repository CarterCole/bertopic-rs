//! Parity with hdbscan 0.8.44 on the fixtures in `fixtures/bertopic-cluster/` (written by
//! `pyref/bertopic-cluster.py`) and `fixtures/shared/`.
//!
//! Two kinds of test. The first feeds hdbscan's own single-linkage tree to `Hdbscan`, so
//! everything after the tree (condensed tree, selection, labels, probabilities and
//! `approximate_predict`) is checked against hdbscan with no MST involved. The second
//! runs the whole pipeline from the points, where equal-weight MST edges can be taken in
//! a different order, so a few labels can differ; those tests report the numbers.

mod common;

use std::collections::HashMap;

use bertopic::cluster::{CondensedRow, Hdbscan, Merge};
use bertopic::{Clusterer, Matrix};
use common::{load_fixture, load_matrix_fixture, matrix_from_fixture};
use serde_json::Value;

fn fixture(rel: &str) -> Value {
    load_fixture(rel).unwrap()
}

fn ints(v: &Value, key: &str) -> Vec<i64> {
    v[key]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_i64().unwrap())
        .collect()
}

fn floats(v: &Value, key: &str) -> Vec<f64> {
    v[key]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

fn matrix(v: &Value, key: &str) -> Matrix {
    matrix_from_fixture(
        &v[key],
        &common::fixtures_dir().join("bertopic-cluster"),
    )
    .unwrap()
}

/// The single-linkage tree from the fixture, in scipy's layout.
fn linkage(v: &Value) -> Vec<Merge> {
    v["single_linkage"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| {
            let r: Vec<f64> = row
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap())
                .collect();
            Merge {
                left: r[0] as usize,
                right: r[1] as usize,
                distance: r[2],
                size: r[3] as usize,
            }
        })
        .collect()
}

/// hdbscan's `condensed_tree_` rows from the fixture.
fn condensed(v: &Value) -> Vec<CondensedRow> {
    let t = &v["condensed_tree"];
    let (p, c, l, s) = (
        ints(t, "parent"),
        ints(t, "child"),
        floats(t, "lambda_val"),
        ints(t, "child_size"),
    );
    (0..p.len())
        .map(|i| CondensedRow {
            parent: p[i] as usize,
            child: c[i] as usize,
            lambda: l[i],
            child_size: s[i] as usize,
        })
        .collect()
}

/// Adjusted Rand index of two labelings.
fn ari(a: &[i64], b: &[i64]) -> f64 {
    let comb2 = |x: f64| x * (x - 1.0) / 2.0;
    let mut cont: HashMap<(i64, i64), f64> = HashMap::new();
    let (mut ra, mut rb): (HashMap<i64, f64>, HashMap<i64, f64>) = (HashMap::new(), HashMap::new());
    for (x, y) in a.iter().zip(b) {
        *cont.entry((*x, *y)).or_default() += 1.0;
        *ra.entry(*x).or_default() += 1.0;
        *rb.entry(*y).or_default() += 1.0;
    }
    let n = a.len() as f64;
    let index: f64 = cont.values().map(|&v| comb2(v)).sum();
    let sa: f64 = ra.values().map(|&v| comb2(v)).sum();
    let sb: f64 = rb.values().map(|&v| comb2(v)).sum();
    let expected = sa * sb / comb2(n);
    let max = 0.5 * (sa + sb);
    (index - expected) / (max - expected)
}

/// Whether two labelings are the same partition up to renumbering, with noise in the same places.
fn same_partition(a: &[i64], b: &[i64]) -> bool {
    let (mut fwd, mut back): (HashMap<i64, i64>, HashMap<i64, i64>) =
        (HashMap::new(), HashMap::new());
    for (x, y) in a.iter().zip(b) {
        if (*x == -1) != (*y == -1) {
            return false;
        }
        if *x == -1 {
            continue;
        }
        if *fwd.entry(*x).or_insert(*y) != *y || *back.entry(*y).or_insert(*x) != *x {
            return false;
        }
    }
    true
}

fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

#[test]
fn condensed_tree_matches_hdbscan_row_for_row() {
    let full = fixture("bertopic-cluster/full.json");
    let mut h = Hdbscan::default();
    h.fit_linkage(&matrix(&full, "data"), &linkage(&full))
        .unwrap();
    let ours = h.condensed_tree().unwrap();
    let theirs = condensed(&full);
    assert_eq!(ours.len(), theirs.len());
    for (a, b) in ours.iter().zip(&theirs) {
        assert_eq!(
            (a.parent, a.child, a.child_size),
            (b.parent, b.child, b.child_size)
        );
        assert!(
            (a.lambda - b.lambda).abs() <= 1e-12 * b.lambda.abs().max(1.0),
            "lambda {} vs {}",
            a.lambda,
            b.lambda
        );
    }
}

#[test]
fn labels_and_probabilities_match_hdbscan_on_its_own_linkage() {
    let full = fixture("bertopic-cluster/full.json");
    let mut h = Hdbscan::default();
    h.fit_linkage(&matrix(&full, "data"), &linkage(&full))
        .unwrap();
    let labels = h.labels().unwrap();
    assert!(
        same_partition(labels, &ints(&full, "labels")),
        "labels are a different partition"
    );
    let diff = max_abs_diff(h.probabilities().unwrap(), &floats(&full, "probabilities"));
    assert!(diff <= 1e-12, "probabilities differ by {diff}");
}

#[test]
fn approximate_predict_matches_hdbscan_on_its_own_linkage() {
    let held = fixture("bertopic-cluster/heldout.json");
    let mut h = Hdbscan::default();
    h.fit_linkage(&matrix(&held, "train"), &linkage(&held))
        .unwrap();
    let train_labels = h.labels().unwrap().to_vec();
    assert!(same_partition(&train_labels, &ints(&held, "labels")));
    assert!(max_abs_diff(h.probabilities().unwrap(), &floats(&held, "probabilities")) <= 1e-12);

    let (labels, probs) = h.approximate_predict(&matrix(&held, "held_out")).unwrap();
    // Compare partitions over training and new points together, so the numbering cannot matter.
    let ours: Vec<i64> = train_labels.iter().chain(&labels).copied().collect();
    let theirs: Vec<i64> = ints(&held, "labels")
        .into_iter()
        .chain(ints(&held, "predicted_labels"))
        .collect();
    assert!(
        same_partition(&ours, &theirs),
        "predicted labels differ from hdbscan.approximate_predict"
    );
    let diff = max_abs_diff(&probs, &floats(&held, "predicted_probabilities"));
    assert!(diff <= 1e-9, "predicted probabilities differ by {diff}");
}

#[test]
fn duplicate_points_match_hdbscan_on_its_own_linkage() {
    // Exact duplicates: zero distances give infinite lambdas and many tied MST edges.
    let dup = fixture("bertopic-cluster/duplicates.json");
    let mut h = Hdbscan::default();
    h.fit_linkage(&matrix(&dup, "data"), &linkage(&dup))
        .unwrap();
    assert_eq!(h.labels().unwrap(), ints(&dup, "labels").as_slice());
    let diff = max_abs_diff(h.probabilities().unwrap(), &floats(&dup, "probabilities"));
    assert!(diff <= 1e-12, "probabilities differ by {diff}");
}

#[test]
fn whole_pipeline_on_reduced_matches_hdbscan_closely() {
    let shared = fixture("shared/pipeline.json");
    let reduced = load_matrix_fixture("shared/pipeline.json", "reduced").unwrap();
    let truth = ints(&shared, "hdbscan_labels");
    let truth_probs = floats(&shared, "hdbscan_probabilities");
    let mut h = Hdbscan::default();
    let labels = h.fit_predict(&reduced).unwrap().topics;
    let probs = h.probabilities().unwrap().to_vec();
    let differing = labels.iter().zip(&truth).filter(|(a, b)| a != b).count();
    let agree_probs: Vec<f64> = (0..truth.len())
        .filter(|&i| labels[i] == truth[i])
        .map(|i| probs[i])
        .collect();
    let agree_truth: Vec<f64> = (0..truth.len())
        .filter(|&i| labels[i] == truth[i])
        .map(|i| truth_probs[i])
        .collect();
    println!(
        "reduced, 240 points: clusters {} (hdbscan {}), noise {} (hdbscan {}), ARI {:.6}, same partition {}, labels differing {}, probabilities: max diff {:.3e} on the {} agreeing points",
        labels.iter().copied().max().unwrap_or(-1) + 1,
        truth.iter().copied().max().unwrap_or(-1) + 1,
        labels.iter().filter(|&&l| l == -1).count(),
        truth.iter().filter(|&&l| l == -1).count(),
        ari(&labels, &truth),
        same_partition(&labels, &truth),
        differing,
        max_abs_diff(&agree_probs, &agree_truth),
        agree_probs.len(),
    );
    assert!(ari(&labels, &truth) >= 0.99);
}

#[test]
fn held_out_prediction_on_mst_fit_matches_hdbscan_closely() {
    let held = fixture("bertopic-cluster/heldout.json");
    let mut h = Hdbscan::default();
    h.fit_predict(&matrix(&held, "train")).unwrap();
    let (labels, _) = h.approximate_predict(&matrix(&held, "held_out")).unwrap();
    let truth = ints(&held, "predicted_labels");
    let agree = labels.iter().zip(&truth).filter(|(a, b)| a == b).count();
    println!(
        "held-out predict, fit on 200 points (MST from hdbscan-rs): {agree} of {} labels equal to hdbscan.approximate_predict's, ARI {:.6}",
        truth.len(),
        ari(&labels, &truth)
    );
    assert!(agree as f64 >= 0.9 * truth.len() as f64);
}

#[test]
fn python_tie_breaking_changes_labels() {
    // hdbscan's own `generic` MST (scipy) and its Boruvka MST have the same weights but
    // break ties differently; their labels differ. That is the variation our pipeline shows.
    let full = fixture("bertopic-cluster/full.json");
    let boruvka = ints(&full, "labels");
    let generic = ints(&full, "generic_labels");
    let differing = boruvka.iter().zip(&generic).filter(|(a, b)| a != b).count();
    println!(
        "hdbscan itself: boruvka and generic MST labels differ in {differing} of {} points",
        boruvka.len()
    );
    assert!(differing > 0);
}
