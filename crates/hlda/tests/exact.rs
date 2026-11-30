//! The sampler targets the exact posterior: on corpora small enough to enumerate
//! every state (paths and levels), the frequency with which the sampler visits each
//! state matches `p(c, z | w)` computed directly from the model's definition.

use std::collections::HashMap;

use hlda::{Corpus, HldaParams, HldaSampler, Init};
use libm::lgamma;

/// A state: each document's path as canonical node labels per level (labels in order
/// of first appearance), and every word's level.
type State = (Vec<Vec<usize>>, Vec<Vec<usize>>);

/// A marginal's name, its exact distribution and the sampled one.
type Marginal = (String, HashMap<String, f64>, HashMap<String, f64>);

/// Relabel each level's nodes by first appearance in document order, so states that
/// differ only in node ids compare equal.
fn canonical(paths: &[Vec<usize>]) -> Vec<Vec<usize>> {
    let depth = paths.first().map_or(0, Vec::len);
    let mut out = vec![vec![0; depth]; paths.len()];
    for l in 0..depth {
        let mut seen = HashMap::new();
        for (d, p) in paths.iter().enumerate() {
            let next = seen.len();
            out[d][l] = *seen.entry(p[l]).or_insert(next);
        }
    }
    out
}

/// Every nested partition of `docs` documents into a tree of `depth` levels, as paths
/// of canonical labels: each document joins an existing child of its parent or a new
/// one, level by level, in order.
fn all_trees(docs: usize, depth: usize) -> Vec<Vec<Vec<usize>>> {
    fn rec(d: usize, docs: usize, depth: usize, paths: &mut Vec<Vec<usize>>, out: &mut Vec<Vec<Vec<usize>>>) {
        if d == docs {
            out.push(canonical(paths));
            return;
        }
        // Choose this document's node at each level 1..depth: an existing child of
        // its parent (a node some earlier document used under the same parent) or a
        // new node, labelled after every node seen so far at that level.
        fn choose(l: usize, d: usize, docs: usize, depth: usize, path: &mut Vec<usize>, paths: &mut Vec<Vec<usize>>, out: &mut Vec<Vec<Vec<usize>>>) {
            if l == depth {
                paths.push(path.clone());
                rec(d + 1, docs, depth, paths, out);
                paths.pop();
                return;
            }
            let mut existing: Vec<usize> =
                paths.iter().filter(|p| p[l - 1] == path[l - 1]).map(|p| p[l]).collect();
            existing.sort_unstable();
            existing.dedup();
            let fresh = paths.iter().map(|p| p[l] + 1).max().unwrap_or(0);
            for node in existing.into_iter().chain(std::iter::once(fresh)) {
                path.push(node);
                choose(l + 1, d, docs, depth, path, paths, out);
                path.pop();
            }
        }
        let mut path = vec![0];
        choose(1, d, docs, depth, &mut path, paths, out);
    }
    let mut out = Vec::new();
    rec(0, docs, depth, &mut Vec::new(), &mut out);
    out
}

/// `ln p(w, z, c)` straight from the model's definition, for one state.
fn log_joint(docs: &[Vec<u32>], v: usize, p: &HldaParams, paths: &[Vec<usize>], levels: &[Vec<usize>]) -> f64 {
    let depth = p.depth;
    let alpha = p.alpha.per_level(depth);
    let alpha_sum: f64 = alpha.iter().sum();
    let mut ll = 0.0;
    // Paths: a CRP at each internal node over the documents through it.
    for l in 0..depth - 1 {
        let mut parents: HashMap<(usize, usize), HashMap<usize, usize>> = HashMap::new();
        for path in paths {
            *parents.entry((l, path[l])).or_default().entry(path[l + 1]).or_default() += 1;
        }
        for children in parents.values() {
            let m: usize = children.values().sum();
            ll += children.len() as f64 * p.gamma.ln() + lgamma(p.gamma) - lgamma(m as f64 + p.gamma);
            ll += children.values().map(|&c| lgamma(c as f64)).sum::<f64>();
        }
    }
    // Levels: a Dirichlet-multinomial per document.
    for ls in levels {
        ll += lgamma(alpha_sum) - lgamma(ls.len() as f64 + alpha_sum);
        for (l, &a) in alpha.iter().enumerate() {
            let c = ls.iter().filter(|&&x| x == l).count() as f64;
            ll += lgamma(c + a) - lgamma(a);
        }
    }
    // Words: a Dirichlet-multinomial per node.
    let mut nodes: HashMap<(usize, usize), Vec<f64>> = HashMap::new();
    for (d, doc) in docs.iter().enumerate() {
        for (&w, &l) in doc.iter().zip(&levels[d]) {
            nodes.entry((l, paths[d][l])).or_insert_with(|| vec![0.0; v])[w as usize] += 1.0;
        }
    }
    for counts in nodes.values() {
        let n: f64 = counts.iter().sum();
        ll += lgamma(v as f64 * p.eta) - lgamma(n + v as f64 * p.eta);
        ll += counts.iter().map(|&c| lgamma(c + p.eta) - lgamma(p.eta)).sum::<f64>();
    }
    ll
}

/// Every assignment of a level in `0..depth` to each word.
fn all_levels(docs: &[Vec<u32>], depth: usize) -> Vec<Vec<Vec<usize>>> {
    let n: usize = docs.iter().map(Vec::len).sum();
    let mut out = Vec::new();
    for code in 0..depth.pow(n as u32) {
        let mut c = code;
        let levels = docs
            .iter()
            .map(|doc| {
                doc.iter()
                    .map(|_| {
                        let l = c % depth;
                        c /= depth;
                        l
                    })
                    .collect()
            })
            .collect();
        out.push(levels);
    }
    out
}

fn check(docs: Vec<Vec<&str>>, params: HldaParams, sweeps: usize, tolerance: f64) {
    let corpus = Corpus::from_tokens(&docs);
    let v = corpus.vocab_size();
    let ids = corpus.ids().to_vec();

    let mut exact: HashMap<State, f64> = HashMap::new();
    for tree in all_trees(ids.len(), params.depth) {
        for levels in all_levels(&ids, params.depth) {
            let lj = log_joint(&ids, v, &params, &tree, &levels);
            exact.insert((tree.clone(), levels), lj);
        }
    }
    let max = exact.values().cloned().fold(f64::NEG_INFINITY, f64::max);
    let z: f64 = exact.values().map(|lj| (lj - max).exp()).sum();

    let mut sampler = HldaSampler::new(&corpus, &params).unwrap();
    for _ in 0..100 {
        sampler.sweep();
    }
    let mut visits: HashMap<State, usize> = HashMap::new();
    for _ in 0..sweeps {
        sampler.sweep();
        let m = sampler.model();
        let paths: Vec<Vec<usize>> = (0..m.num_docs()).map(|d| m.doc_path(d).to_vec()).collect();
        let levels: Vec<Vec<usize>> = (0..m.num_docs()).map(|d| m.doc_levels(d).to_vec()).collect();
        let state = (canonical(&paths), levels);
        // The sampler's log likelihood is this state's log joint.
        let lj = exact.get(&state).unwrap_or_else(|| panic!("sampler visited an unlisted state {state:?}"));
        let last = *sampler.log_likelihood().last().unwrap();
        assert!((lj - last).abs() < 1e-9 * lj.abs().max(1.0), "log joint {lj} vs sampler {last}");
        *visits.entry(state).or_default() += 1;
    }
    let n = sweeps as f64;
    let posterior = |lj: f64| (lj - max).exp() / z;
    let tv = |exact: &HashMap<String, f64>, seen: &HashMap<String, f64>| {
        exact.iter().map(|(k, p)| (p - seen.get(k).unwrap_or(&0.0)).abs()).sum::<f64>() / 2.0
    };
    // Marginals: the tree's shape, and each word's level.
    let mut marginals: Vec<Marginal> = Vec::new();
    let mut add = |name: String, key: &dyn Fn(&State) -> String| {
        let mut e: HashMap<String, f64> = HashMap::new();
        for (s, &lj) in &exact {
            *e.entry(key(s)).or_default() += posterior(lj);
        }
        let mut o: HashMap<String, f64> = HashMap::new();
        for (s, &c) in &visits {
            *o.entry(key(s)).or_default() += c as f64 / n;
        }
        marginals.push((name, e, o));
    };
    add("tree".into(), &|s: &State| format!("{:?}", s.0));
    for (d, doc) in ids.iter().enumerate() {
        for i in 0..doc.len() {
            add(format!("level of word {i} of document {d}"), &|s: &State| s.1[d][i].to_string());
        }
    }
    for (name, e, o) in &marginals {
        let t = tv(e, o);
        assert!(t < tolerance, "{name}: total variation {t}\nexact {e:?}\nsampled {o:?}");
    }
    // The whole joint, loosely: with thousands of states, sampling noise alone is a
    // few hundredths.
    let full: f64 = exact
        .iter()
        .map(|(s, &lj)| (posterior(lj) - *visits.get(s).unwrap_or(&0) as f64 / n).abs())
        .sum::<f64>()
        / 2.0;
    eprintln!("{} states, total variation {full:.4} over states, {:.4} at most over marginals", exact.len(),
        marginals.iter().map(|(_, e, o)| tv(e, o)).fold(0.0, f64::max));
    assert!(full < 0.08, "total variation {full} between the sampler and the exact posterior");
}

#[test]
fn the_papers_sampler_matches_the_exact_posterior_at_depth_2() {
    let docs = vec![vec!["a", "b", "a"], vec!["a", "c"], vec!["c", "b"]];
    let params = HldaParams {
        depth: 2,
        alpha: 0.5.into(),
        eta: 0.5,
        gamma: 1.0,
        seed: 1,
        init: Init::Random,
        extra_moves: false,
        ..HldaParams::default()
    };
    check(docs, params, 200_000, 0.01);
}

#[test]
fn the_papers_sampler_matches_the_exact_posterior_at_depth_3() {
    let docs = vec![vec!["a", "b"], vec!["a", "c"], vec!["c"]];
    let params = HldaParams {
        depth: 3,
        alpha: vec![1.0, 0.5, 0.3].into(),
        eta: 0.3,
        gamma: 0.7,
        seed: 2,
        init: Init::Random,
        extra_moves: false,
        ..HldaParams::default()
    };
    check(docs, params, 200_000, 0.01);
}

#[test]
fn extra_moves_keep_the_exact_posterior_at_depth_2() {
    let docs = vec![vec!["a", "b", "a"], vec!["a", "c"], vec!["c", "b"]];
    let params =
        HldaParams { depth: 2, alpha: 0.5.into(), eta: 0.5, gamma: 1.0, seed: 3, extra_moves: true, ..HldaParams::default() };
    check(docs, params, 200_000, 0.01);
}

#[test]
fn extra_moves_keep_the_exact_posterior_at_depth_3() {
    let docs = vec![vec!["a", "b"], vec!["a", "c"], vec!["c"]];
    let params = HldaParams {
        depth: 3,
        alpha: vec![1.0, 0.5, 0.3].into(),
        eta: 0.3,
        gamma: 0.7,
        seed: 4,
        init: Init::Sequential,
        extra_moves: true,
        ..HldaParams::default()
    };
    check(docs, params, 200_000, 0.01);
}
