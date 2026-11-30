//! 20 Newsgroups benchmark, the Rust side: BERTopic's default stages on the documents
//! and embeddings `pyref/bench_newsgroups.py prepare` wrote, for comparison with the
//! Python fits it makes (`pyref/bench_score.py` scores both).
//!
//! ```text
//! cargo run --release -p bertopic-rs --example newsgroups -- DERIVED SEED [rust|python-umap] [tree]
//! ```
//!
//! With `tree`, it also builds BERTopic's topic hierarchy (`hierarchical_topics` on the
//! c-TF-IDF, Ward linkage) and writes its merges and text tree into the run.
//!
//! Mode `emb:NAME` fits on any embeddings file `DERIVED/NAME.json` (for example
//! `emb:hub/hub_mean`, the model-exper hub's canonical representation) and writes
//! `runs/rust_NAME_seedN.json` (with `/` as `-`). With `agree=A,B,...`, each listed
//! embeddings file is also sent through `transform`, and the run records how often a
//! document lands in the topic it got from the fit.
//!
//! `DERIVED` is the benchmark's `derived/` folder. `rust` (the default) runs the whole
//! Rust pipeline: UMAP (15 neighbours, 5 components, min_dist 0, cosine, the seed),
//! HDBSCAN (min_cluster_size 10), CountVectorizer with English stop words, and
//! class-based TF-IDF. `python-umap` skips our UMAP and starts from the reduced
//! embeddings of Python's fit with the same seed, so differences from Python then come
//! from the later stages alone. No embedder is set, as in the Python fit, so BERTopic's
//! English preprocessing applies. Writes `runs/rust_seedN.json` or
//! `runs/rust_pyumap_seedN.json`.

use std::path::{Path, PathBuf};
use std::time::Instant;

use bertopic::vectorizers::{ClassTfidf, CountVectorizer, StopWords};
use bertopic::{BERTopic, Error, Matrix, Params, Reducer, RepresentationModel, Result, Stages};

// The embeddings files use the fixtures' matrix format (`rows`, `cols`, and an `f32_file`
// beside the JSON), so read them with the tests' reader.
#[path = "../src/test_support.rs"]
mod test_support;
use test_support::matrix_from_fixture;

fn read_json(path: &Path) -> Result<serde_json::Value> {
    let text = std::fs::read_to_string(path).map_err(|e| Error::Other(format!("{}: {e}", path.display())))?;
    Ok(serde_json::from_str(&text)?)
}

fn read_matrix(path: &Path) -> Result<Matrix> {
    let header = read_json(path)?;
    matrix_from_fixture(&header["embeddings"], path.parent().unwrap_or(Path::new(".")))
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let derived = PathBuf::from(args.first().map_or("/Users/carter/Code/ai/corpora/20newsgroups/derived", String::as_str));
    let seed: u64 = args.get(1).map_or(Ok(0), |s| s.parse()).map_err(|e| Error::Param(format!("seed: {e}")))?;
    let mode = args.get(2).map_or("rust", String::as_str);
    let tree = args.iter().skip(3).any(|a| a == "tree");
    let agree: Vec<String> = args
        .iter()
        .skip(3)
        .filter_map(|a| a.strip_prefix("agree="))
        .flat_map(|l| l.split(',').map(String::from).collect::<Vec<_>>())
        .collect();

    let docs_json = read_json(&derived.join("docs.json"))?;
    let docs: Vec<String> = serde_json::from_value(docs_json["docs"].clone())?;
    let refs: Vec<&str> = docs.iter().map(String::as_str).collect();
    let (input, reducer, out_name): (Matrix, Box<dyn Reducer>, String) = match mode {
        "rust" => (
            read_matrix(&derived.join("minilm.json"))?,
            Box::new(bertopic::dimensionality::Umap::new(seed).n_neighbors(15).n_components(5).min_dist(0.0)),
            format!("rust_seed{seed}.json"),
        ),
        "python-umap" => (
            read_matrix(&derived.join(format!("runs/python_reduced_seed{seed}.json")))?,
            Box::new(bertopic::dimensionality::Identity),
            format!("rust_pyumap_seed{seed}.json"),
        ),
        other => match other.strip_prefix("emb:") {
            Some(name) => (
                read_matrix(&derived.join(format!("{name}.json")))?,
                Box::new(bertopic::dimensionality::Umap::new(seed).n_neighbors(15).n_components(5).min_dist(0.0)),
                format!("rust_{}_seed{seed}.json", name.replace('/', "-")),
            ),
            None => return Err(Error::Param(format!("unknown mode {other:?}"))),
        },
    };

    let mut vectorizer = CountVectorizer::default();
    vectorizer.stop_words = StopWords::English;
    let stages = Stages {
        embedder: None,
        reducer,
        clusterer: Box::new(bertopic::cluster::Hdbscan::new(10)),
        vectorizer: Box::new(vectorizer),
        weighting: Box::new(ClassTfidf::new()),
        reduction_clusterer: None,
        representation: RepresentationModel { main: Vec::new(), aspects: Vec::new() },
    };
    let mut model = BERTopic::new(stages, Params::default());
    let t0 = Instant::now();
    let (topics, _) = model.fit_transform(&refs, Some(&input))?;
    let seconds = t0.elapsed().as_secs_f64();

    let words: serde_json::Map<String, serde_json::Value> = model
        .get_topics()?
        .iter()
        .map(|(t, ws)| (t.to_string(), serde_json::json!(ws.iter().take(10).map(|(w, _)| w.as_str()).collect::<Vec<_>>())))
        .collect();
    let n_topics = model.topic_ids()?.iter().filter(|&&t| t != -1).count();
    let outliers = topics.iter().filter(|&&t| t == -1).count();
    let runs = derived.join("runs");
    std::fs::create_dir_all(&runs)?;
    let mut record = serde_json::json!({
        "impl": match mode {
            "rust" => "rust".to_string(),
            "python-umap" => "rust on python umap".to_string(),
            other => format!("rust on {}", other.trim_start_matches("emb:")),
        },
        "seed": seed,
        "fit_seconds": seconds,
        "topics": topics,
        "topic_words": words,
    });
    if tree {
        let t0 = Instant::now();
        let hier = model.hierarchical_topics(&refs, true)?;
        let rows: Vec<serde_json::Value> = hier
            .iter()
            .map(|r| {
                serde_json::json!({
                    "parent_id": r.parent_id,
                    "parent_name": r.parent_name,
                    "topics": r.topics,
                    "child_left_id": r.child_left_id,
                    "child_right_id": r.child_right_id,
                    "distance": r.distance,
                })
            })
            .collect();
        record["hierarchy"] = serde_json::json!(rows);
        record["hierarchy_seconds"] = serde_json::json!(t0.elapsed().as_secs_f64());
        record["topic_tree"] = serde_json::json!(BERTopic::get_topic_tree(&hier, None, false));
        println!("hierarchy: {} merges in {:.1?}", rows.len(), t0.elapsed());
    }
    if !agree.is_empty() {
        let mut out = serde_json::Map::new();
        for name in &agree {
            let m = read_matrix(&derived.join(format!("{name}.json")))?;
            let (assigned, _) = model.transform(&refs, Some(&m))?;
            let fitted: Vec<usize> = (0..topics.len()).filter(|&i| topics[i] != -1).collect();
            let same = fitted.iter().filter(|&&i| assigned[i] == topics[i]).count();
            let share = same as f64 / fitted.len().max(1) as f64;
            println!("{name}: {:.1}% of the fitted documents land in their own topic", 100.0 * share);
            out.insert(name.clone(), serde_json::json!({ "same_topic": share, "assigned": assigned }));
        }
        record["agreement"] = serde_json::Value::Object(out);
    }
    std::fs::write(runs.join(&out_name), serde_json::to_string(&record)?)?;
    println!("{mode} seed {seed}: {n_topics} topics, {outliers} outliers, {seconds:.1}s -> {out_name}");
    Ok(())
}
