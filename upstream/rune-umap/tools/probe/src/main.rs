//! Quality probe for one checkout of rune-umap: fits scikit-learn's digits for seeds
//! 1-10 (embeddings written out for HDBSCAN scoring in Python), and scores upstream's
//! own test datasets (tests/quality.rs) by trustworthiness over seeds 1-10.
//! Usage: probe DIGITS_CSV OUT_DIR LABEL [LAST_SEED (default 10)] [digits-only]

use rune_umap::{Metric, Umap, trustworthiness};
use std::io::Write;
use std::time::Instant;

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 11) as f64 / (1u64 << 53) as f64) - 0.5
    }
}

/// tests/quality.rs's blobs(n_clusters, per, dim, seed).
fn blobs(n_clusters: usize, per: usize, dim: usize, seed: u64) -> Vec<Vec<f64>> {
    let mut rng = Lcg(seed);
    let mut pts = Vec::new();
    for c in 0..n_clusters {
        let centre: Vec<f64> = (0..dim).map(|d| if d % n_clusters == c { 10.0 } else { 0.0 }).collect();
        for _ in 0..per {
            pts.push(centre.iter().map(|x| x + rng.next() + rng.next()).collect());
        }
    }
    pts
}

/// tests/quality.rs's swiss_roll(n, seed).
fn swiss_roll(n: usize, seed: u64) -> Vec<Vec<f64>> {
    let mut rng = Lcg(seed);
    (0..n)
        .map(|_| {
            let t = 1.5 * std::f64::consts::PI * 2.0f64.mul_add(rng.next() + 0.5, 1.0);
            let h = 20.0 * (rng.next() + 0.5);
            vec![t * t.cos(), h, t * t.sin()]
        })
        .collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (csv, out, label) = (&args[1], &args[2], &args[3]);
    let last_seed: u64 = args.get(4).map_or(10, |s| s.parse().unwrap());
    let digits_only = args.get(5).is_some_and(|s| s == "digits-only");
    let digits: Vec<Vec<f64>> = std::fs::read_to_string(csv)
        .unwrap()
        .lines()
        .map(|l| l.split(',').skip(1).map(|x| x.parse().unwrap()).collect())
        .collect();

    let mut secs = Vec::new();
    for seed in 1..=last_seed {
        let t = Instant::now();
        let f = Umap::new()
            .n_neighbors(15)
            .n_components(5)
            .min_dist(0.0)
            .metric(Metric::Euclidean)
            .random_seed(seed)
            .try_fit(&digits)
            .unwrap();
        secs.push(t.elapsed().as_secs_f64());
        let mut w = std::fs::File::create(format!("{out}/{label}_seed{seed}.csv")).unwrap();
        for row in &f.embedding {
            let line: Vec<String> = row.iter().map(|x| format!("{x:.9}")).collect();
            writeln!(w, "{}", line.join(",")).unwrap();
        }
    }
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    if digits_only {
        println!("{label}\tdigits_fit_s={:.3} over {} seeds", mean(&secs), secs.len());
        return;
    }

    // Upstream's own quality tests, same parameters, seeds 1-10 instead of the default.
    let mut tb = Vec::new();
    let mut ts = Vec::new();
    for seed in 1..=10u64 {
        let pts = blobs(3, 40, 8, 1);
        let f = Umap::new().n_neighbors(10).n_epochs(200).random_seed(seed).try_fit(&pts).unwrap();
        tb.push(trustworthiness(&pts, &f.embedding, 10, Metric::Euclidean).unwrap());
        let pts = swiss_roll(300, 7);
        let f = Umap::new().n_neighbors(12).n_epochs(200).random_seed(seed).try_fit(&pts).unwrap();
        ts.push(trustworthiness(&pts, &f.embedding, 10, Metric::Euclidean).unwrap());
    }
    let min = |v: &[f64]| v.iter().copied().fold(f64::INFINITY, f64::min);
    println!(
        "{label}\tdigits_fit_s={:.3}\tblobs_tw_mean={:.4}\tblobs_tw_min={:.4}\tswiss_tw_mean={:.4}\tswiss_tw_min={:.4}",
        mean(&secs), mean(&tb), min(&tb), mean(&ts), min(&ts)
    );
}
