//! hLDA on a stratified sample of 20 Newsgroups, for comparing its word-based tree with
//! BERTopic's topic hierarchy (`pyref/bench_tree.py` scores both against the
//! newsgroups and their families).
//!
//! Reads the sample `pyref/bench_newsgroups.py hlda-tokens` writes
//! (`DERIVED/hlda_tokens.json`), fits a depth-3 tree (root, branches, leaves) with
//! tomotopy's other defaults, and writes each document's path and every node's parent,
//! size and top words to `DERIVED/runs/hlda_seedN.json`; when `eta`, `gamma` or `alpha`
//! is given (tomotopy's defaults are 0.01, 0.1 and 0.1), to a name with each given one,
//! such as `hlda_eta{eta}_seedN.json` or `hlda_eta{eta}_alpha{alpha}_seedN.json`.
//!
//! ```text
//! cargo run --release -p hlda --example hlda_newsgroups -- DERIVED [iterations] [seed] [eta] [gamma] [alpha]
//! ```

use std::path::PathBuf;
use std::time::Instant;

use hlda::{Corpus, HldaParams, HldaSampler};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(derived) = args.first().map(PathBuf::from) else {
        eprintln!("usage: hlda_newsgroups DERIVED [iterations] [seed] [eta] [gamma] [alpha]");
        std::process::exit(2);
    };
    let iterations: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(300);
    let seed: u64 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(0);
    let eta: Option<f64> = args.get(3).and_then(|s| s.parse().ok());
    let gamma: Option<f64> = args.get(4).and_then(|s| s.parse().ok());
    let alpha: Option<f64> = args.get(5).and_then(|s| s.parse().ok());

    let text = std::fs::read_to_string(derived.join("hlda_tokens.json")).expect("hlda_tokens.json");
    let sample: serde_json::Value = serde_json::from_str(&text).expect("sample json");
    let tokens: Vec<Vec<String>> = serde_json::from_value(sample["tokens"].clone()).expect("tokens");
    let corpus = Corpus::from_tokens(&tokens);
    let mut params = HldaParams { depth: 3, seed, iterations, ..HldaParams::default() };
    // The settings given, which name the run: ("eta", 0.5), ...
    let mut given = Vec::new();
    if let Some(eta) = eta {
        params.eta = eta;
        given.push(("eta", eta));
    }
    if let Some(gamma) = gamma {
        params.gamma = gamma;
        given.push(("gamma", gamma));
    }
    if let Some(alpha) = alpha {
        params.alpha = alpha.into();
        given.push(("alpha", alpha));
    }
    println!(
        "{} documents, {} tokens, {} words; depth 3, eta {}, gamma {}, alpha {:?}, {iterations} sweeps, seed {seed}",
        corpus.num_docs(),
        corpus.num_tokens(),
        corpus.vocab_size(),
        params.eta,
        params.gamma,
        params.alpha
    );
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
        "impl": std::iter::once("hlda".to_string()).chain(given.iter().map(|(k, v)| format!("{k} {v}"))).collect::<Vec<_>>().join(" "),
        "eta": params.eta,
        "gamma": params.gamma,
        "alpha": params.alpha.per_level(3),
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
    let name: String = given.iter().map(|(k, v)| format!("_{k}{v}")).collect();
    let out = runs.join(format!("hlda{name}_seed{seed}.json"));
    std::fs::write(&out, serde_json::to_string(&record).expect("json")).expect("write run");
    let branches = model.nodes().iter().filter(|n| n.level == 1).count();
    let leaves = model.leaves().count();
    println!("{} nodes: {branches} branches, {leaves} leaves; {seconds:.1}s -> {}", model.nodes().len(), out.display());
}
