//! hLDA on a stratified sample of 20 Newsgroups, for comparing its word-based tree with
//! BERTopic's topic hierarchy (`pyref/bench_tree.py` scores both against the
//! newsgroups and their families).
//!
//! Reads the sample `pyref/bench_newsgroups.py hlda-tokens` writes, fits a depth-3 tree
//! (root, branches, leaves) with tomotopy's other defaults, and writes each document's
//! path and every node's parent, size and top words to `runs/hlda_seedN.json` (or
//! `runs/hlda_eta{eta}_seedN.json` when `eta` is given; tomotopy's default is 0.01).
//!
//! ```text
//! cargo run --release -p hlda --example hlda_newsgroups -- DERIVED [iterations] [seed] [eta]
//! ```

use std::path::PathBuf;
use std::time::Instant;

use hlda::{Corpus, HldaParams, HldaSampler};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let derived = PathBuf::from(args.first().map_or("/Users/carter/Code/ai/corpora/20newsgroups/derived", String::as_str));
    let iterations: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(300);
    let seed: u64 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(0);
    let eta: Option<f64> = args.get(3).and_then(|s| s.parse().ok());

    let text = std::fs::read_to_string(derived.join("hlda_tokens.json")).expect("hlda_tokens.json");
    let sample: serde_json::Value = serde_json::from_str(&text).expect("sample json");
    let tokens: Vec<Vec<String>> = serde_json::from_value(sample["tokens"].clone()).expect("tokens");
    let corpus = Corpus::from_tokens(&tokens);
    println!(
        "{} documents, {} tokens, {} words; depth 3, eta {}, {iterations} sweeps, seed {seed}",
        corpus.num_docs(),
        corpus.num_tokens(),
        corpus.vocab_size(),
        eta.unwrap_or(HldaParams::default().eta)
    );

    let mut params = HldaParams { depth: 3, seed, iterations, ..HldaParams::default() };
    if let Some(eta) = eta {
        params.eta = eta;
    }
    let t = Instant::now();
    let mut sampler = HldaSampler::new(&corpus, &params).expect("sampler");
    println!("initialised in {:.1?}", t.elapsed());
    let t = Instant::now();
    for i in 0..iterations {
        sampler.sweep();
        if (i + 1) % 25 == 0 || i + 1 == iterations {
            let ll = sampler.log_likelihood();
            println!("sweep {:>4}: log likelihood {:.0}, {:.2?} per sweep", i + 1, ll[ll.len() - 1], t.elapsed() / (i + 1) as u32);
        }
    }
    let seconds = t.elapsed().as_secs_f64();
    let model = sampler.into_model();

    let nodes: Vec<serde_json::Value> = model
        .nodes()
        .iter()
        .map(|n| {
            serde_json::json!({
                "id": n.id,
                "parent": n.parent,
                "level": n.level,
                "num_docs": n.num_docs,
                "top_words": model.top_words(n.id, 10).iter().map(|(w, _)| *w).collect::<Vec<_>>(),
            })
        })
        .collect();
    let paths: Vec<Vec<usize>> = (0..model.num_docs()).map(|d| model.doc_path(d).to_vec()).collect();
    let record = serde_json::json!({
        "impl": match eta { Some(e) => format!("hlda eta {e}"), None => "hlda".to_string() },
        "eta": params.eta,
        "seed": seed,
        "iterations": iterations,
        "fit_seconds": seconds,
        "doc_index": sample["doc_index"],
        "labels": sample["labels"],
        "paths": paths,
        "nodes": nodes,
        "log_likelihood": model.log_likelihood(),
        "tree": model.tree(6),
    });
    let runs = derived.join("runs");
    std::fs::create_dir_all(&runs).expect("runs folder");
    let out = match eta {
        Some(e) => runs.join(format!("hlda_eta{e}_seed{seed}.json")),
        None => runs.join(format!("hlda_seed{seed}.json")),
    };
    std::fs::write(&out, serde_json::to_string(&record).expect("json")).expect("write run");
    let branches = model.nodes().iter().filter(|n| n.level == 1).count();
    let leaves = model.leaves().count();
    println!("{} nodes: {branches} branches, {leaves} leaves; {seconds:.1}s -> {}", model.nodes().len(), out.display());
}
