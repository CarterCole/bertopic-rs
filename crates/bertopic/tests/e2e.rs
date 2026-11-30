//! End to end: the real stage crates on the 240 shared sentences, against BERTopic's
//! topics from Python (`fixtures/shared/pipeline.json`).
//!
//! Not run by default. It needs the stage crates from the other units to be merged, so
//! it is behind the `e2e` feature and `#[ignore]`:
//!
//! ```text
//! cargo test -p bertopic --features e2e -- --ignored
//! ```
//!
//! It loads no neural model. The embedder is `bertopic_embed::Precomputed` over the
//! shared fixtures, which keeps the embedder present (so `language` is off, as in the
//! Python run) without starting a model.
//!
//! The check is loose on purpose. UMAP and HDBSCAN are not bit-reproducible across
//! implementations, and the reduce unit measured the Rust UMAP against BERTopic's topics
//! at an adjusted Rand index of 0.28 to 0.63 across seeds (mean 0.43, against 0.59 for
//! umap-learn itself). The threshold below is that floor, not a parity claim.

#![cfg(feature = "e2e")]

use std::collections::BTreeMap;

use bertopic::{BERTopic, NrTopics, Params, RepresentationModel, Stages};
use bertopic_core::{Matrix, Representation, Topic, load_fixture, load_matrix_fixture};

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

/// The documents, the vocabulary words, and the strings BERTopic embeds during the fit
/// (the empty string and each topic's joined words, for MMR), with their shared embeddings
/// stacked, for the precomputed embedder.
fn lookup_table(docs: &[String]) -> (Vec<String>, Matrix) {
    let emb = load_matrix_fixture("shared/embeddings.json", "embeddings").expect("embeddings");
    let words_json: serde_json::Value = load_fixture("shared/vocab_embeddings.json").expect("word fixture");
    let words: Vec<String> = words_json["words"]
        .as_array()
        .expect("words")
        .iter()
        .map(|w| w.as_str().expect("word").to_string())
        .collect();
    let word_emb = load_matrix_fixture("shared/vocab_embeddings.json", "embeddings").expect("word embeddings");
    let embedded: serde_json::Value = load_fixture("shared/embedded_strings.json").expect("embedded strings fixture");
    let extra: Vec<String> = embedded["strings"]
        .as_array()
        .expect("strings")
        .iter()
        .map(|w| w.as_str().expect("string").to_string())
        .collect();
    let extra_emb = load_matrix_fixture("shared/embedded_strings.json", "embeddings").expect("embedded string embeddings");
    let mut texts: Vec<String> = docs.to_vec();
    texts.extend(words);
    texts.extend(extra);
    let mut data = emb.data().to_vec();
    data.extend_from_slice(word_emb.data());
    data.extend_from_slice(extra_emb.data());
    (texts.clone(), Matrix::new(texts.len(), emb.cols(), data).expect("stacked embeddings"))
}

#[test]
#[ignore = "needs the merged stage crates; run with --features e2e -- --ignored"]
fn real_stages_find_topics_close_to_python() {
    let p: serde_json::Value = load_fixture("shared/pipeline.json").expect("pipeline fixture");
    let docs: Vec<String> = p["docs"].as_array().expect("docs").iter().map(|d| d.as_str().expect("doc").to_string()).collect();
    let refs: Vec<&str> = docs.iter().map(String::as_str).collect();
    let emb = load_matrix_fixture("shared/embeddings.json", "embeddings").expect("embeddings");

    let (texts, vectors) = lookup_table(&docs);
    let text_refs: Vec<&str> = texts.iter().map(String::as_str).collect();
    let precomputed = bertopic_embed::Precomputed::new(&text_refs, &vectors).expect("precomputed embedder");

    // The stages of the Python run: UMAP (15 neighbours, 5 components, min_dist 0, seed 42),
    // HDBSCAN (min_cluster_size 10), CountVectorizer and c-TF-IDF with their defaults, and
    // the KeyBERTInspired and MaximalMarginalRelevance(diversity 0.3) aspects.
    let aspects: Vec<(String, Vec<Box<dyn Representation>>)> = vec![
        (
            "KeyBERT".to_string(),
            vec![Box::new(bertopic_represent::KeyBertInspired { random_state: 42, ..Default::default() })],
        ),
        (
            "MMR".to_string(),
            vec![Box::new(bertopic_represent::MaximalMarginalRelevance { diversity: 0.3, ..Default::default() })],
        ),
    ];
    let stages = Stages {
        embedder: Some(Box::new(precomputed)),
        reducer: Box::new(bertopic_reduce::Umap::new(42).n_neighbors(15).n_components(5).min_dist(0.0)),
        clusterer: Box::new(bertopic_cluster::Hdbscan::new(10)),
        vectorizer: Box::new(bertopic_ctfidf::CountVectorizer::default()),
        weighting: Box::new(bertopic_ctfidf::ClassTfidf::new()),
        reduction_clusterer: Some(Box::new(bertopic_cluster::Hdbscan::new(2))),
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
