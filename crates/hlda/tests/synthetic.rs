//! hLDA on corpora generated from a known tree.

use hlda::{Corpus, Hlda, HldaParams, HldaSampler, Init};

/// splitmix64, for generating test corpora independently of the crate's generator.
struct Gen(u64);

impl Gen {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
}

/// The planted tree: a root, `branches` children of it, and `leaves` children of
/// each, every node with its own `words_per_node` words (named after the node, so
/// the root's are "root0", "root1", ..., branch 1's "b1w0", ..., leaf 1.0's
/// "l1.0w0", ...).
struct Planted {
    corpus: Corpus,
    /// Each document's (branch, leaf within branch).
    truth: Vec<(usize, usize)>,
}

fn planted(branches: usize, leaves: usize, docs_per_leaf: usize, words_per_doc: usize, seed: u64) -> Planted {
    const WORDS_PER_NODE: usize = 8;
    let mut g = Gen(seed);
    let mut docs = Vec::new();
    let mut truth = Vec::new();
    for b in 0..branches {
        for l in 0..leaves {
            for _ in 0..docs_per_leaf {
                // Level proportions: at least 0.2 at each level, the rest from a flat
                // Dirichlet (normalised exponentials), so every document has words
                // enough at every level to say where it belongs.
                let e: Vec<f64> = (0..3).map(|_| -(1.0 - g.uniform()).ln()).collect();
                let sum: f64 = e.iter().sum();
                let theta: Vec<f64> = e.iter().map(|x| 0.2 + 0.4 * x / sum).collect();
                let doc: Vec<String> = (0..words_per_doc)
                    .map(|_| {
                        let u = g.uniform();
                        let w = g.below(WORDS_PER_NODE);
                        if u < theta[0] {
                            format!("root{w}")
                        } else if u < theta[0] + theta[1] {
                            format!("b{b}w{w}")
                        } else {
                            format!("l{b}.{l}w{w}")
                        }
                    })
                    .collect();
                docs.push(doc);
                truth.push((b, l));
            }
        }
    }
    Planted { corpus: Corpus::from_tokens(&docs), truth }
}

/// Every planted leaf's documents share one fitted leaf, different planted leaves get
/// different fitted leaves, and the same holds one level up for the branches.
fn assert_tree_recovered(model: &Hlda, p: &Planted) {
    for level in 1..=2 {
        let key = |d: usize| if level == 1 { (p.truth[d].0, 0) } else { p.truth[d] };
        let mut fitted_of = std::collections::BTreeMap::new();
        for d in 0..p.truth.len() {
            let node = model.doc_path(d)[level];
            let prev = *fitted_of.entry(key(d)).or_insert(node);
            assert_eq!(prev, node, "level {level}: documents of planted node {:?} split\n{model}", key(d));
        }
        let distinct: std::collections::BTreeSet<_> = fitted_of.values().collect();
        assert_eq!(distinct.len(), fitted_of.len(), "level {level}: planted nodes merged\n{model}");
        let live = model.nodes().iter().filter(|n| n.level == level).count();
        assert_eq!(live, fitted_of.len(), "level {level}: extra nodes\n{model}");
    }
    // The root holds the shared words: its 8 most frequent words are exactly them.
    let top: Vec<&str> = model.top_words(0, 8).into_iter().map(|(w, _)| w).collect();
    assert!(top.iter().all(|w| w.starts_with("root")), "root's words {top:?}\n{model}");
    // And each leaf's most frequent words are mostly its own, the rest its ancestors'
    // (a branch's word can sit at the branch or in each of its leaves at nearly equal
    // probability, and the paper's sampler moves one word at a time between them).
    for leaf in model.leaves() {
        let d = (0..p.truth.len()).find(|&d| model.doc_leaf(d) == leaf.id).unwrap();
        let (b, l) = p.truth[d];
        let own = format!("l{b}.{l}w");
        let branch = format!("b{b}w");
        let top: Vec<&str> = model.top_words(leaf.id, 8).into_iter().map(|(w, _)| w).collect();
        let owned = top.iter().filter(|w| w.starts_with(&own)).count();
        let lineage = top.iter().all(|w| w.starts_with(&own) || w.starts_with(&branch) || w.starts_with("root"));
        assert!(owned >= 6 && lineage, "leaf {} words {top:?}\n{model}", leaf.id);
    }
}

fn params(seed: u64, iterations: usize) -> HldaParams {
    HldaParams { depth: 3, seed, iterations, ..HldaParams::default() }
}

#[test]
fn recovers_a_planted_three_level_tree() {
    let p = planted(2, 2, 25, 60, 1);
    let model = Hlda::fit(&p.corpus, &params(42, 200)).unwrap();
    assert_tree_recovered(&model, &p);
    assert_eq!(model.root().num_docs, 100);
    assert_eq!(model.nodes().len(), 1 + 2 + 4);
}

#[test]
fn recovers_planted_trees_across_seeds() {
    // A wider tree (3 branches of 3 leaves), 20 corpus and sampler seeds. Gibbs
    // sampling can stall in a local mode, so require 18 of 20; 19 recover (seed 2
    // keeps one leaf's documents under a duplicate of its branch).
    let mut recovered = 0;
    for seed in 0..20 {
        let p = planted(3, 3, 15, 60, 100 + seed);
        let model = Hlda::fit(&p.corpus, &params(seed, 200)).unwrap();
        if std::panic::catch_unwind(|| assert_tree_recovered(&model, &p)).is_ok() {
            recovered += 1;
        }
    }
    eprintln!("{recovered} of 20 planted trees recovered");
    assert!(recovered >= 18, "{recovered} of 20 planted trees recovered");
}

#[test]
fn log_likelihood_rises_over_burn_in() {
    // From tomotopy's random start, which leaves the most to burn in.
    let p = planted(2, 2, 25, 60, 2);
    let model = Hlda::fit(&p.corpus, &HldaParams { init: Init::Random, ..params(3, 100) }).unwrap();
    let ll = model.log_likelihood();
    assert_eq!(ll.len(), 101);
    assert!(ll.iter().all(|x| x.is_finite()));
    let mean = |s: &[f64]| s.iter().sum::<f64>() / s.len() as f64;
    // Above the initial state, and the late sweeps above the early ones.
    assert!(ll[100] > ll[0] + 100.0, "{} vs {}", ll[100], ll[0]);
    assert!(mean(&ll[1..6]) < mean(&ll[90..]), "{ll:?}");
}

#[test]
fn a_seed_reproduces_a_run_exactly() {
    let p = planted(2, 2, 20, 40, 3);
    let a = Hlda::fit(&p.corpus, &params(11, 40)).unwrap();
    let b = Hlda::fit(&p.corpus, &params(11, 40)).unwrap();
    assert_eq!(a.log_likelihood(), b.log_likelihood()); // bit for bit
    assert_eq!(a.nodes(), b.nodes());
    for d in 0..a.num_docs() {
        assert_eq!(a.doc_path(d), b.doc_path(d));
        assert_eq!(a.doc_levels(d), b.doc_levels(d));
    }
    assert_eq!(a.tree(10), b.tree(10));
    let c = Hlda::fit(&p.corpus, &params(12, 40)).unwrap();
    assert_ne!(a.log_likelihood(), c.log_likelihood());
}

#[test]
fn counts_stay_consistent_after_every_sweep() {
    // A small eta and large gamma make the sampler open and prune many nodes.
    let p = planted(2, 3, 8, 30, 4);
    for (eta, gamma) in [(0.01, 0.1), (0.001, 5.0), (1.0, 0.01)] {
        let params = HldaParams { depth: 4, eta, gamma, seed: 5, extra_moves: true, ..HldaParams::default() };
        let mut s = HldaSampler::new(&p.corpus, &params).unwrap();
        s.validate().unwrap();
        let mut max_nodes = 0;
        for i in 0..30 {
            s.sweep();
            s.validate().unwrap_or_else(|e| panic!("eta {eta} gamma {gamma} sweep {i}: {e}"));
            max_nodes = max_nodes.max(s.model().nodes().len());
        }
        assert_eq!(s.sweeps(), 30);
        let model = s.into_model();
        // Every document's path runs root to leaf through linked nodes.
        for d in 0..model.num_docs() {
            let path = model.doc_path(d);
            assert_eq!(path.len(), 4);
            assert_eq!(path[0], 0);
            for l in 1..4 {
                assert_eq!(model.node(path[l]).parent, Some(path[l - 1]));
                assert_eq!(model.node(path[l]).level, l);
            }
            assert_eq!(model.doc_topics(d).len(), model.doc_words(d).len());
        }
        // Node totals add up to the corpus, and documents per level to the corpus too.
        let words: usize = model.nodes().iter().map(|n| n.num_words).sum();
        assert_eq!(words, p.corpus.num_tokens());
        for l in 0..4 {
            let docs: usize = model.nodes().iter().filter(|n| n.level == l).map(|n| n.num_docs).sum();
            assert_eq!(docs, model.num_docs());
        }
        assert!(max_nodes >= 4);
    }
}

#[test]
fn ids_and_tree_printout() {
    let p = planted(2, 2, 10, 40, 5);
    let model = Hlda::fit(&p.corpus, &params(1, 100)).unwrap();
    // Depth-first ids: each node's parent comes before it, and its subtree follows it.
    for n in model.nodes() {
        if let Some(parent) = n.parent {
            assert!(parent < n.id);
            assert!(model.node(parent).children.contains(&n.id));
        }
        let docs: Vec<usize> = model.node_docs(n.id).collect();
        assert_eq!(docs.len(), n.num_docs);
        assert!(docs.iter().all(|&d| model.doc_path(d)[n.level] == n.id));
    }
    let per_level: Vec<usize> = (0..3).map(|l| model.nodes_at(l).count()).collect();
    assert_eq!(per_level.iter().sum::<usize>(), model.nodes().len());
    assert_eq!(per_level[0], 1);
    assert_eq!(model.leaves().count(), per_level[2]);
    let tree = model.tree(3);
    let lines: Vec<&str> = tree.lines().collect();
    assert_eq!(lines.len(), model.nodes().len());
    assert!(lines[0].starts_with("| #0 ("), "{tree}");
    assert!(lines[1].starts_with("|   #1 ("), "{tree}");
    assert!(lines[2].starts_with("|     #2 ("), "{tree}");
    let root = model.root();
    assert!(lines[0].starts_with(&format!("| #0 ({}, {}) : root", root.num_words, root.num_docs)), "{tree}");
    assert_eq!(format!("{model}"), model.tree(5));
}

#[test]
fn rejects_bad_parameters() {
    let p = planted(1, 1, 2, 5, 6);
    for bad in [
        HldaParams { depth: 1, ..HldaParams::default() },
        HldaParams { eta: 0.0, ..HldaParams::default() },
        HldaParams { gamma: -1.0, ..HldaParams::default() },
        HldaParams { alpha: vec![0.1, 0.1, 0.1].into(), ..HldaParams::default() },
        HldaParams { alpha: f64::NAN.into(), ..HldaParams::default() },
    ] {
        assert!(Hlda::fit(&p.corpus, &bad).is_err(), "{bad:?}");
    }
    assert!(hlda::Corpus::from_ids(vec![vec![0, 3]], vec!["a".into(), "b".into()]).is_err());
}

#[test]
fn per_level_alpha_and_empty_documents() {
    let docs = vec![vec!["a", "b", "c"], vec![], vec!["a", "d"], vec!["e"]];
    let corpus = Corpus::from_tokens(&docs);
    let params = HldaParams { depth: 3, alpha: vec![1.0, 0.5, 0.25].into(), iterations: 20, ..HldaParams::default() };
    let model = Hlda::fit(&corpus, &params).unwrap();
    assert_eq!(model.doc_path(1).len(), 3);
    assert!(model.doc_levels(1).is_empty());
    assert_eq!(model.root().num_docs, 4);
}
