//! End to end: the real stages on the 240 shared sentences, against BERTopic's
//! topics from Python (`fixtures/shared/pipeline.json`).
//!
//! The embedder is the real all-MiniLM-L6-v2 (`bertopic::backend::SentenceTransformer`,
//! from the Hugging Face cache), because the representation models embed words and
//! joined topic words that depend on the topics this fit finds. The documents start
//! from the shared Python embeddings, which the Rust embedder matches to 1e-6.
//!
//! The check is loose on purpose. UMAP and HDBSCAN are not bit-reproducible across
//! implementations: the Rust UMAP draws its own random numbers, so seed 42 here is not
//! umap-learn's seed 42. Over seeds 1 to 50 the reduce unit measured HDBSCAN on the Rust
//! UMAP against BERTopic's topics at a mean adjusted Rand index of 0.56, against 0.58 for
//! umap-learn's own output; seed 42 gives 0.44. The threshold below is a floor, not a
//! parity claim.

use std::collections::BTreeMap;

mod common;

use bertopic::{BERTopic, NrTopics, Params, Representation, RepresentationModel, Stages, Topic};
use common::{load_fixture, load_matrix_fixture};

/// Adjusted Rand index of two labelings of the same items.
fn adjusted_rand(a: &[Topic], b: &[Topic]) -> f64 {
    let mut joint: BTreeMap<(Topic, Topic), f64> = BTreeMap::new();
    let mut rows: BTreeMap<Topic, f64> = BTreeMap::new();
    let mut cols: BTreeMap<Topic, f64> = BTreeMap::new();
    for (x, y) in a.iter().zip(b) {
        *joint.entry((*x, *y)).or_insert(0.0) += 1.0;
        *rows.entry(*x).or_insert(0.0) += 1.0;
        *cols.entry(*y).or_insert(0.0) += 1.0;
    }
    let choose2 = |n: f64| n * (n - 1.0) / 2.0;
    let index: f64 = joint.values().map(|n| choose2(*n)).sum();
    let sum_rows: f64 = rows.values().map(|n| choose2(*n)).sum();
    let sum_cols: f64 = cols.values().map(|n| choose2(*n)).sum();
    let n = a.len() as f64;
    let expected = sum_rows * sum_cols / choose2(n);
    let max = (sum_rows + sum_cols) / 2.0;
    (index - expected) / (max - expected)
}

#[test]
fn real_stages_find_topics_close_to_python() {
    let p: serde_json::Value = load_fixture("shared/pipeline.json").expect("pipeline fixture");
    let docs: Vec<String> = p["docs"].as_array().expect("docs").iter().map(|d| d.as_str().expect("doc").to_string()).collect();
    let refs: Vec<&str> = docs.iter().map(String::as_str).collect();
    let emb = load_matrix_fixture("shared/embeddings.json", "embeddings").expect("embeddings");

    let embedder = bertopic::backend::SentenceTransformer::from_hub("sentence-transformers/all-MiniLM-L6-v2", &bertopic::backend::cpu_device())
        .expect("all-MiniLM-L6-v2");

    // The stages of the Python run: UMAP (15 neighbours, 5 components, min_dist 0, seed 42),
    // HDBSCAN (min_cluster_size 10), CountVectorizer and c-TF-IDF with their defaults, and
    // the KeyBERTInspired and MaximalMarginalRelevance(diversity 0.3) aspects.
    let aspects: Vec<(String, Vec<Box<dyn Representation>>)> = vec![
        (
            "KeyBERT".to_string(),
            vec![Box::new(bertopic::representation::KeyBertInspired { random_state: 42, ..Default::default() })],
        ),
        (
            "MMR".to_string(),
            vec![Box::new(bertopic::representation::MaximalMarginalRelevance { diversity: 0.3, ..Default::default() })],
        ),
    ];
    let stages = Stages {
        embedder: Some(Box::new(embedder)),
        reducer: Box::new(bertopic::dimensionality::Umap::new(42).n_neighbors(15).n_components(5).min_dist(0.0)),
        clusterer: Box::new(bertopic::cluster::Hdbscan::new(10)),
        vectorizer: Box::new(bertopic::vectorizers::CountVectorizer::default()),
        weighting: Box::new(bertopic::vectorizers::ClassTfidf::new()),
        reduction_clusterer: Some(Box::new(bertopic::cluster::Hdbscan::new(2))),
        representation: RepresentationModel { main: Vec::new(), aspects },
    };
    let mut model = BERTopic::new(stages, Params::default());
    let (topics, _) = model.fit_transform(&refs, Some(&emb)).expect("fit");
    assert!(model.topic_ids().expect("ids").len() > 2, "the fit should find topics, not one cluster");

    let python: Vec<Topic> = p["topics"].as_array().expect("topics").iter().map(|t| t.as_i64().expect("topic")).collect();
    let ari = adjusted_rand(&topics, &python);
    println!("adjusted Rand index against Python's topics: {ari:.3}");
    assert!(ari >= 0.25, "adjusted Rand index against Python's topics: {ari:.3}");

    // Reducing to the Python count must run end to end on the real stages too.
    model.reduce_topics(&refs, NrTopics::Fixed(4), false).expect("reduce");
    assert_eq!(model.topic_ids().expect("ids").len(), 4);
}
