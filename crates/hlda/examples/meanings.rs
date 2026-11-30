//! hLDA on the shared meanings corpus: 120 English sentences in 12 topics and a
//! paraphrase of each that shares few or no words with it, tokenised as scikit-learn's
//! CountVectorizer does with English stop words removed (`pyref/hlda.py`).
//!
//! Fits a depth-3 tree with tomotopy's defaults, prints it, times the sweeps, and
//! counts how often a sentence and its paraphrase share a leaf or a branch, split by
//! whether they share any word.
//!
//! Run with: `cargo run --release -p hlda --example meanings [iterations] [seed] [extra]`

use std::collections::BTreeSet;
use std::time::Instant;

use hlda::{Corpus, HldaParams, HldaSampler};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let iterations: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(1000);
    let seed: u64 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(0);
    let extra = args.get(3).is_some_and(|s| s == "extra");

    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures/hlda/meanings_tokens.json");
    let fixture: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let tokens: Vec<Vec<String>> = serde_json::from_value(fixture["tokens"].clone()).unwrap();
    let topic: Vec<usize> = serde_json::from_value(fixture["topic"].clone()).unwrap();
    let topics: Vec<String> = serde_json::from_value(fixture["topics"].clone()).unwrap();
    let corpus = Corpus::from_tokens(&tokens);
    let n = corpus.num_docs() / 2;
    println!(
        "{} documents, {} tokens, {} words; depth 3, {iterations} sweeps, seed {seed}, extra moves {extra}",
        corpus.num_docs(),
        corpus.num_tokens(),
        corpus.vocab_size()
    );

    let params = HldaParams { depth: 3, seed, iterations, extra_moves: extra, ..HldaParams::default() };
    let t = Instant::now();
    let mut sampler = HldaSampler::new(&corpus, &params).unwrap();
    let init = t.elapsed();
    let t = Instant::now();
    for _ in 0..iterations {
        sampler.sweep();
    }
    let per_sweep = t.elapsed() / iterations.max(1) as u32;
    let model = sampler.into_model();
    let ll = model.log_likelihood();
    println!(
        "initialisation {init:?}, {per_sweep:?} per sweep; log likelihood {:.1} -> {:.1} ({:.3} per word)",
        ll[0],
        ll[ll.len() - 1],
        model.ll_per_word()
    );
    let leaves = model.leaves().count();
    let branches = model.nodes().iter().filter(|t| t.level == 1).count();
    println!("{} nodes: 1 root, {branches} branches, {leaves} leaves\n", model.nodes().len());
    print!("{}", model.tree(5));

    // Sentence i and its paraphrase n + i.
    let (mut leaf, mut branch, mut sharing, mut leaf_sharing, mut branch_sharing) = (0, 0, 0, 0, 0);
    for i in 0..n {
        let (a, b) = (model.doc_path(i), model.doc_path(n + i));
        let words: BTreeSet<&String> = tokens[i].iter().collect();
        let shares = tokens[n + i].iter().any(|w| words.contains(w));
        sharing += usize::from(shares);
        if a[2] == b[2] {
            leaf += 1;
            leaf_sharing += usize::from(shares);
        }
        if a[1] == b[1] {
            branch += 1;
            branch_sharing += usize::from(shares);
        }
    }
    println!(
        "\n{sharing} of {n} pairs share a word. Same leaf: {leaf} pairs ({leaf_sharing} sharing a word, {} not). \
         Same branch: {branch} pairs ({branch_sharing} sharing a word, {} not).",
        leaf - leaf_sharing,
        branch - branch_sharing
    );

    // What chance gives: the expected number of the n pairs on one node if each
    // pair were two documents drawn at random without replacement.
    let all = model.num_docs() as f64;
    for level in 1..=2 {
        let same: f64 = model
            .nodes()
            .iter()
            .filter(|t| t.level == level)
            .map(|t| (t.num_docs * t.num_docs.saturating_sub(1)) as f64)
            .sum::<f64>()
            / (all * (all - 1.0));
        println!("by chance, {:.1} pairs would share a {}", same * n as f64, if level == 1 { "branch" } else { "leaf" });
    }

    // How well branches and leaves line up with the 12 topics: the share of documents
    // in a node from its most common topic, weighted by node size.
    for level in 1..=2 {
        let mut majority = 0;
        for node in model.nodes().iter().filter(|t| t.level == level) {
            let mut counts = vec![0; topics.len()];
            for d in (0..model.num_docs()).filter(|&d| model.doc_path(d)[level] == node.id) {
                counts[topic[d]] += 1;
            }
            majority += counts.iter().max().unwrap();
        }
        println!(
            "level {level}: {majority} of {} documents are in a node with their node's most common topic",
            model.num_docs()
        );
    }
}
