//! Checks that the end of the upstream patch series computes exactly what the vendored
//! rune-umap in bertopic-rs computes: graph, initial layout, fit and transform, bit for bit.

use series::{KnnMethod, Metric, Umap};
use vendored::{KnnMethod as VKnn, Metric as VMetric, Umap as VUmap};

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 11) as f64 / (1u64 << 53) as f64) - 0.5
    }
}

fn blobs(k: usize, per: usize, dim: usize, spread: f64, seed: u64) -> (Vec<Vec<f64>>, Vec<i64>) {
    let mut r = Lcg(seed);
    let mut pts = Vec::new();
    let mut labels = Vec::new();
    for c in 0..k {
        let centre: Vec<f64> = (0..dim).map(|d| if d % k == c { spread } else { 0.0 }).collect();
        for _ in 0..per {
            pts.push(centre.iter().map(|x| x + r.next() + r.next()).collect());
            labels.push(c as i64);
        }
    }
    (pts, labels)
}

fn swiss(n: usize, seed: u64) -> Vec<Vec<f64>> {
    let mut r = Lcg(seed);
    (0..n)
        .map(|_| {
            let t = 1.5 * std::f64::consts::PI * 2.0f64.mul_add(r.next() + 0.5, 1.0);
            let h = 20.0 * (r.next() + 0.5);
            vec![t * t.cos(), h, t * t.sin()]
        })
        .collect()
}

fn noise(n: usize, dim: usize, seed: u64) -> Vec<Vec<f64>> {
    let mut r = Lcg(seed);
    (0..n).map(|_| (0..dim).map(|_| r.next()).collect()).collect()
}

/// Isolated tight pairs far apart: many components (more than 2 * dim).
fn pairs(count: usize) -> Vec<Vec<f64>> {
    (0..2 * count)
        .map(|i| vec![100.0 * (i / 2) as f64, (i % 2) as f64 * 0.01, ((i / 2) as f64).sin() * 50.0])
        .collect()
}

fn bits(rows: &[Vec<f64>]) -> Vec<u64> {
    rows.iter().flatten().map(|x| x.to_bits()).collect()
}

#[derive(Clone, Copy)]
struct Case {
    k: usize,
    nc: usize,
    metric: usize,
    spectral: bool,
    seed: u64,
    epochs: Option<usize>,
    nnd: bool,
    min_dist: f64,
}

fn metric(i: usize) -> (Metric, VMetric) {
    match i {
        0 => (Metric::Euclidean, VMetric::Euclidean),
        1 => (Metric::Cosine, VMetric::Cosine),
        2 => (Metric::Manhattan, VMetric::Manhattan),
        _ => (Metric::Correlation, VMetric::Correlation),
    }
}

fn build(c: Case) -> (Umap, VUmap) {
    let (m, vm) = metric(c.metric);
    let mut s = Umap::new()
        .n_neighbors(c.k)
        .n_components(c.nc)
        .metric(m)
        .spectral_init(c.spectral)
        .random_seed(c.seed)
        .min_dist(c.min_dist)
        .knn_method(if c.nnd { KnnMethod::NnDescent } else { KnnMethod::Exact });
    let mut v = VUmap::new()
        .n_neighbors(c.k)
        .n_components(c.nc)
        .metric(vm)
        .spectral_init(c.spectral)
        .random_seed(c.seed)
        .min_dist(c.min_dist)
        .knn_method(if c.nnd { VKnn::NnDescent } else { VKnn::Exact });
    if let Some(e) = c.epochs {
        s = s.n_epochs(e);
        v = v.n_epochs(e);
    }
    (s, v)
}

fn main() {
    let (b3, b3_labels) = blobs(3, 40, 8, 10.0, 1);
    let (far, _) = blobs(2, 30, 4, 1000.0, 2);
    let (b5, b5_labels) = blobs(5, 120, 20, 6.0, 4);
    let datasets: Vec<(&str, Vec<Vec<f64>>, Option<Vec<i64>>)> = vec![
        ("blobs 3x40x8", b3, Some(b3_labels)),
        ("swiss roll 300", swiss(300, 7), None),
        ("two far blobs (2 components)", far, None),
        ("11 isolated pairs", pairs(11), None),
        ("blobs 5x120x20 (Lanczos)", b5, Some(b5_labels)),
        ("noise 200x50", noise(200, 50, 9), None),
    ];
    let mut checked = 0;
    let mut failures = 0;
    for (name, pts, labels) in &datasets {
        for (ci, c) in [
            Case { k: 15, nc: 2, metric: 0, spectral: true, seed: 42, epochs: None, nnd: false, min_dist: 0.1 },
            Case { k: 10, nc: 5, metric: 1, spectral: true, seed: 1, epochs: Some(200), nnd: false, min_dist: 0.0 },
            Case { k: 5, nc: 2, metric: 2, spectral: false, seed: 3, epochs: Some(100), nnd: false, min_dist: 0.1 },
            Case { k: 8, nc: 3, metric: 3, spectral: true, seed: 7, epochs: Some(8), nnd: false, min_dist: 0.5 },
            Case { k: 12, nc: 2, metric: 0, spectral: true, seed: 11, epochs: Some(150), nnd: true, min_dist: 0.1 },
        ]
        .into_iter()
        .enumerate()
        {
            if c.k >= pts.len() {
                continue;
            }
            let (s, v) = build(c);
            let g = s.try_graph(pts).unwrap();
            let vg = v.try_graph(pts).unwrap();
            let gb: Vec<(usize, usize, u64)> = g.iter().map(|&(i, j, w)| (i, j, w.to_bits())).collect();
            let vgb: Vec<(usize, usize, u64)> = vg.iter().map(|&(i, j, w)| (i, j, w.to_bits())).collect();
            let init_same = bits(&s.try_initial_layout(pts).unwrap()) == bits(&v.try_initial_layout(pts).unwrap());
            let f = s.try_fit(pts).unwrap();
            let vf = v.try_fit(pts).unwrap();
            let fit_same = bits(&f.embedding) == bits(&vf.embedding);
            let probe: Vec<Vec<f64>> = pts.iter().take(7).map(|p| p.iter().map(|x| x + 0.01).collect()).collect();
            let tr_same = bits(&f.try_transform(&probe).unwrap()) == bits(&vf.try_transform(&probe).unwrap());
            let mut ok = gb == vgb && init_same && fit_same && tr_same;
            let mut sup = String::new();
            if let Some(l) = labels {
                let a = s.try_fit_supervised(pts, l).unwrap();
                let b = v.try_fit_supervised(pts, l).unwrap();
                let semi: Vec<Option<i64>> = l.iter().enumerate().map(|(i, &x)| (i % 3 != 0).then_some(x)).collect();
                let c2 = s.fit_semi_supervised(pts, &semi).unwrap();
                let d2 = v.fit_semi_supervised(pts, &semi).unwrap();
                let same = bits(&a.embedding) == bits(&b.embedding) && bits(&c2.embedding) == bits(&d2.embedding);
                ok &= same;
                sup = format!(", supervised+semi {}", if same { "same" } else { "DIFFERENT" });
            }
            checked += 1;
            if !ok {
                failures += 1;
            }
            println!(
                "{name:30} case {ci}: graph {} ({} edges), init {}, fit {}, transform {}{sup}",
                if gb == vgb { "same" } else { "DIFFERENT" },
                g.len(),
                if init_same { "same" } else { "DIFFERENT" },
                if fit_same { "same" } else { "DIFFERENT" },
                if tr_same { "same" } else { "DIFFERENT" },
            );
        }
    }
    println!("{checked} configurations, {failures} with any difference");
    if failures > 0 {
        std::process::exit(1);
    }
}
