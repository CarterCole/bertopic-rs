//! `fit_transform` and the topic and document accessors, checked against
//! `fixtures/shared/pipeline.json`: BERTopic fitted in Python on the 240 shared
//! documents with precomputed embeddings, UMAP, HDBSCAN, CountVectorizer and c-TF-IDF.
//!
//! Two runs. The first gives the reducer, clusterer, vectorizer and weighting the
//! fixture's outputs. The second uses the real counting and c-TF-IDF definitions and
//! records what the vectorizer is given, which checks the per-topic joining too.

mod common;

use std::cell::RefCell;
use std::rc::Rc;

use bertopic::{
    BERTopic, Csr, DistributionOptions, Matrix, Params, Prediction, RepresentationModel, Result, Stages, Topic, Vectorizer,
    Weighting,
};
use common::pipeline::*;
use common::{fixtures_dir, matrix_from_fixture};
use serde_json::Value;

fn shared_matrix(value: &Value) -> Matrix {
    matrix_from_fixture(value, &fixtures_dir().join("shared")).expect("matrix")
}

fn csr(value: &Value) -> Csr {
    serde_json::from_value(value.clone()).expect("csr")
}

/// Stages whose clustering, counting and weighting are the fixture's outputs.
fn fixture_stages(p: &Value) -> Stages {
    let counts = csr(&p["counts_per_topic"]);
    Stages {
        embedder: Some(Box::new(LookupEmbedder::new())),
        reducer: Box::new(FixedReducer { fit: shared_matrix(&p["reduced"]), transform: None }),
        clusterer: Box::new(FixedClusterer {
            fit: Prediction {
                topics: topics(&p["hdbscan_labels"]),
                probabilities: Some(floats(&p["hdbscan_probabilities"])),
            },
            predict: None,
        }),
        vectorizer: Box::new(FixtureVectorizer::new(strings(&p["vocabulary"]), counts.clone())),
        weighting: Box::new(FixtureWeighting::new(csr(&p["c_tf_idf"]), &counts)),
        reduction_clusterer: None,
        representation: RepresentationModel::default(),
    }
}

/// Stages whose clustering is the fixture's but whose text steps are real.
fn real_text_stages(p: &Value, log: Rc<RefCell<Vec<String>>>) -> Stages {
    Stages {
        embedder: Some(Box::new(LookupEmbedder::new())),
        reducer: Box::new(FixedReducer { fit: shared_matrix(&p["reduced"]), transform: None }),
        clusterer: Box::new(FixedClusterer {
            fit: Prediction {
                topics: topics(&p["hdbscan_labels"]),
                probabilities: Some(floats(&p["hdbscan_probabilities"])),
            },
            predict: None,
        }),
        vectorizer: Box::new(RecordingVectorizer { inner: CountVectorizerDefault::new(), log }),
        weighting: Box::new(ClassTfidf::new()),
        reduction_clusterer: None,
        representation: RepresentationModel::default(),
    }
}

/// Records the documents the vectorizer is fitted on, then counts as usual.
struct RecordingVectorizer {
    inner: CountVectorizerDefault,
    log: Rc<RefCell<Vec<String>>>,
}

impl Vectorizer for RecordingVectorizer {
    fn fit_transform(&mut self, docs: &[&str]) -> Result<Csr> {
        self.log.borrow_mut().extend(docs.iter().map(|d| d.to_string()));
        self.inner.fit_transform(docs)
    }

    fn transform(&self, docs: &[&str]) -> Result<Csr> {
        self.inner.transform(docs)
    }

    fn vocabulary(&self) -> &[String] {
        self.inner.vocabulary()
    }
}

/// Each topic's documents joined by spaces, in topic order (BERTopic's per-topic text).
fn joined_per_topic(docs: &[String], doc_topics: &[Topic], ids: &[Topic]) -> Vec<String> {
    ids.iter()
        .map(|t| {
            docs.iter()
                .zip(doc_topics)
                .filter(|(_, topic)| *topic == t)
                .map(|(d, _)| d.as_str())
                .collect::<Vec<_>>()
                .join(" ")
        })
        .collect()
}

fn check_fit_outputs(model: &BERTopic, p: &Value) {
    let info = model.get_topic_info().expect("info");
    let expected_topics = topics(&p["topic_info"]["Topic"]);
    let expected_counts = topics(&p["topic_info"]["Count"]);
    let expected_names = strings(&p["topic_info"]["Name"]);
    assert_eq!(info.len(), expected_topics.len());
    for (i, row) in info.iter().enumerate() {
        assert_eq!(row.topic, expected_topics[i], "topic id at row {i}");
        assert_eq!(row.count as i64, expected_counts[i], "count of topic {}", row.topic);
        assert_eq!(
            sorted_parts(&row.name),
            sorted_parts(&expected_names[i]),
            "name of topic {} (words in a tie may come out in another order)",
            row.topic
        );
    }

    let main = topic_words_fixture(&p["topic_words"]["Main"]);
    for t in topics(&p["topic_ids"]) {
        let actual = model.get_topic(t).expect("fitted").expect("topic present");
        assert_same_ranking(&format!("Main words of topic {t}"), &main[&t], actual);
    }

    let reps = p["representative_docs"].as_object().expect("object");
    for (t, docs) in reps {
        let topic: Topic = t.parse().expect("topic");
        let got = model.get_representative_docs(Some(topic)).expect("fitted").unwrap_or_default();
        assert_same_docs(&format!("representative docs of topic {topic}"), &strings(docs), &got);
    }
}

/// The name's words after the topic id, as a sorted list: tied words may come out in a
/// different order, and the name is built from them.
fn sorted_parts(name: &str) -> Vec<String> {
    let mut parts: Vec<String> = name.split('_').skip(1).map(str::to_string).collect();
    parts.sort();
    parts
}

#[test]
fn fit_transform_reproduces_python_with_fixture_stages() {
    let p = fixture("shared/pipeline.json");
    let docs = shared_docs();
    let d = refs(&docs);
    let mut model = BERTopic::new(fixture_stages(&p), Params::default());
    let (doc_topics, probs) = model.fit_transform(&d, Some(&shared_embeddings())).expect("fit");

    assert_eq!(doc_topics, topics(&p["topics"]), "topic of each document");
    let expected_probs = floats(&p["probabilities"]);
    let probs = probs.expect("probabilities");
    assert_eq!(probs.len(), expected_probs.len());
    for (i, (e, a)) in expected_probs.iter().zip(&probs).enumerate() {
        assert_close(&format!("probability {i}"), *e, *a, 1e-6);
    }
    assert_eq!(model.topic_ids().expect("ids"), topics(&p["topic_ids"]).as_slice());
    check_fit_outputs(&model, &p);

    let dist = model
        .approximate_distribution(&d, &DistributionOptions::default())
        .expect("distribution");
    let expected = shared_matrix(&p["approximate_distribution"]);
    assert_eq!((dist.rows(), dist.cols()), (expected.rows(), expected.cols()));
    for (i, (e, a)) in expected.data().iter().zip(dist.data()).enumerate() {
        assert_close(&format!("distribution entry {i}"), *e, *a, 1e-5);
    }
}

#[test]
fn text_steps_reproduce_python_counts_and_c_tf_idf() {
    let p = fixture("shared/pipeline.json");
    let docs = shared_docs();
    let d = refs(&docs);
    let log = Rc::new(RefCell::new(Vec::new()));
    let mut model = BERTopic::new(real_text_stages(&p, Rc::clone(&log)), Params::default());
    model.fit_transform(&d, Some(&shared_embeddings())).expect("fit");

    // The vectorizer saw each topic's documents joined by spaces, in topic order.
    let expected = joined_per_topic(&docs, &topics(&p["topics"]), &topics(&p["topic_ids"]));
    assert_eq!(*log.borrow(), expected, "per-topic text given to the vectorizer");

    // The counting and c-TF-IDF definitions reproduce the fixture's matrices.
    let want_counts = csr(&p["counts_per_topic"]);
    let mut vec = CountVectorizerDefault::new();
    let counts = vec.fit_transform(&refs(&expected)).expect("counts");
    assert_eq!(counts, want_counts, "counts_per_topic");
    assert_eq!(vec.vocabulary(), strings(&p["vocabulary"]).as_slice());
    let c = ClassTfidf::new().fit_transform(&counts).expect("c-TF-IDF");
    let want = csr(&p["c_tf_idf"]);
    assert_eq!(c.indices(), want.indices());
    for (i, (e, a)) in want.values().iter().zip(c.values()).enumerate() {
        assert!((e - a).abs() <= 1e-9 * e.abs().max(1e-12), "c-TF-IDF value {i}: {e} vs {a}");
    }

    // And the same numbers come out of the whole pipeline.
    let main = topic_words_fixture(&p["topic_words"]["Main"]);
    for t in topics(&p["topic_ids"]) {
        let actual = model.get_topic(t).expect("fitted").expect("present");
        assert_same_ranking(&format!("Main words of topic {t}"), &main[&t], actual);
    }
    check_fit_outputs(&model, &p);
}

#[test]
fn document_info_and_representatives_agree_with_the_fit() {
    let p = fixture("shared/pipeline.json");
    let docs = shared_docs();
    let d = refs(&docs);
    let mut model = BERTopic::new(fixture_stages(&p), Params::default());
    model.fit_transform(&d, Some(&shared_embeddings())).expect("fit");
    let info = model.get_document_info(&d).expect("document info");
    let doc_topics = topics(&p["topics"]);
    let probs = floats(&p["probabilities"]);
    for (i, row) in info.iter().enumerate() {
        assert_eq!(row.topic, doc_topics[i]);
        assert_eq!(row.document, docs[i]);
        assert_close("probability", probs[i], row.probability.expect("probability"), 1e-6);
    }
    let representatives = info.iter().filter(|r| r.representative).count();
    let expected: usize = p["representative_docs"]
        .as_object()
        .expect("object")
        .values()
        .map(|v| v.as_array().expect("array").len())
        .sum();
    assert_eq!(representatives, expected, "documents flagged as representative");
}

#[test]
fn fit_rejects_settings_it_does_not_support() {
    let p = fixture("shared/pipeline.json");
    let docs = shared_docs();
    let d = refs(&docs);

    let params = Params { calculate_probabilities: true, ..Params::default() };
    let mut model = BERTopic::new(fixture_stages(&p), params);
    assert!(model.fit_transform(&d, Some(&shared_embeddings())).is_err());

    // Without an embedder, documents cannot be embedded.
    let mut stages = fixture_stages(&p);
    stages.embedder = None;
    let mut model = BERTopic::new(stages, Params::default());
    assert!(model.fit_transform(&d, None).is_err());
    assert!(model.find_topics("bread", 5).is_err());
}

#[test]
fn accessors_need_a_fit() {
    let p = fixture("shared/pipeline.json");
    let model = BERTopic::new(fixture_stages(&p), Params::default());
    assert!(!model.is_fitted());
    assert!(model.get_topic_info().is_err());
    assert!(model.topics().is_err());
}
