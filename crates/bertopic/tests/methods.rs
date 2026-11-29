//! The methods the shared fixture does not cover, checked against
//! `fixtures/bertopic/methods.json` (written by `pyref/bertopic.py`): a fit of the same
//! 240 documents, then reduce_topics (to 4, and "auto"), reduce_outliers, find_topics,
//! transform, approximate_distribution with padding, and update_topics.

mod common;

use bertopic::{BERTopic, DistributionOptions, NrTopics, OutlierStrategy, Params, RepresentationModel, Stages, UpdateOptions};
use bertopic_core::{Clusterer, Prediction, Topic};
use common::*;
use serde_json::Value;

/// Stages fed the Python run's coordinates, labels and held-out points. With
/// `auto_labels`, the reduction clusterer is the Python HDBSCAN on topic vectors.
fn stages(m: &Value, auto: bool) -> Stages {
    let reduction_clusterer: Option<Box<dyn Clusterer>> = if auto {
        Some(Box::new(FixedClusterer {
            fit: Prediction { topics: topics(&m["auto_labels"]), probabilities: None },
            predict: None,
        }))
    } else {
        None
    };
    Stages {
        embedder: Some(Box::new(LookupEmbedder::new())),
        reducer: Box::new(FixedReducer {
            fit: bertopic_matrix(&m["reduced"]),
            transform: Some(bertopic_matrix(&m["transform"]["umap"])),
        }),
        clusterer: Box::new(FixedClusterer {
            fit: Prediction {
                topics: topics(&m["hdbscan_labels"]),
                probabilities: Some(floats(&m["hdbscan_probabilities"])),
            },
            predict: Some(Prediction {
                topics: topics(&m["transform"]["labels"]),
                probabilities: Some(floats(&m["transform"]["strengths"])),
            }),
        }),
        vectorizer: Box::new(CountVectorizerDefault::new()),
        weighting: Box::new(ClassTfidf::new()),
        reduction_clusterer,
        representation: RepresentationModel::default(),
    }
}

fn fitted(m: &Value, auto: bool) -> BERTopic {
    let docs = shared_docs();
    let mut model = BERTopic::new(stages(m, auto), Params::default());
    model.fit_transform(&refs(&docs), Some(&shared_embeddings())).expect("fit");
    model
}

fn main_words(model: &BERTopic) -> Vec<(Topic, Vec<(String, f32)>)> {
    model.get_topics().expect("fitted").iter().map(|(t, w)| (*t, w.clone())).collect()
}

fn assert_main_matches(label: &str, model: &BERTopic, expected: &Value) {
    let want = topic_words_fixture(expected);
    let got = model.get_topics().expect("fitted");
    assert_eq!(got.keys().copied().collect::<Vec<_>>(), want.keys().copied().collect::<Vec<_>>(), "{label}: topics");
    for (t, words) in got {
        assert_same_ranking(&format!("{label}: Main words of topic {t}"), &want[t], words);
    }
}

fn assert_docs_match(label: &str, model: &BERTopic, expected: &Value) {
    for (t, docs) in expected.as_object().expect("object") {
        let topic: Topic = t.parse().expect("topic");
        let got = model.get_representative_docs(Some(topic)).expect("fitted").unwrap_or_default();
        assert_same_docs(&format!("{label}: representative docs of topic {topic}"), &strings(docs), &got);
    }
}

#[test]
fn fit_matches_the_python_refit() {
    let m = fixture("bertopic/methods.json");
    let model = fitted(&m, false);
    assert_eq!(model.topics().expect("topics"), topics(&m["topics"]).as_slice());
    assert_main_matches("fit", &model, &m["fit_main"]);
    assert_docs_match("fit", &model, &m["fit_representative_docs"]);

    let expected = bertopic_matrix(&m["topic_embeddings"]);
    let got = model.topic_embeddings().expect("fitted").expect("embeddings");
    assert_eq!((got.rows(), got.cols()), (expected.rows(), expected.cols()));
    for (i, (e, a)) in expected.data().iter().zip(got.data()).enumerate() {
        assert_close(&format!("topic embedding entry {i}"), *e, *a, 1e-4);
    }
}

#[test]
fn reduce_topics_to_four_matches_python() {
    let m = fixture("bertopic/methods.json");
    let mut model = fitted(&m, false);
    let docs = shared_docs();
    model.reduce_topics(&refs(&docs), NrTopics::Fixed(4), false).expect("reduce");
    let want = &m["reduce_4"];
    assert_eq!(model.topics().expect("topics"), topics(&want["topics"]).as_slice());
    assert_main_matches("reduce 4", &model, &want["main"]);
    assert_docs_match("reduce 4", &model, &want["representative_docs"]);
    let sizes = model.topic_sizes().expect("sizes");
    for (t, n) in want["sizes"].as_object().expect("sizes") {
        assert_eq!(sizes[&t.parse::<Topic>().expect("topic")] as i64, n.as_i64().expect("count"), "size of {t}");
    }
    let expected = bertopic_matrix(&want["topic_embeddings"]);
    let got = model.topic_embeddings().expect("fitted").expect("embeddings");
    for (i, (e, a)) in expected.data().iter().zip(got.data()).enumerate() {
        assert_close(&format!("merged embedding entry {i}"), *e, *a, 1e-4);
    }
}

#[test]
fn reduce_topics_on_c_tf_idf_runs_and_reaches_the_count() {
    let m = fixture("bertopic/methods.json");
    let mut model = fitted(&m, false);
    let docs = shared_docs();
    model.reduce_topics(&refs(&docs), NrTopics::Fixed(3), true).expect("reduce");
    let mut ids = model.topic_ids().expect("ids").to_vec();
    ids.retain(|t| *t != -1);
    assert_eq!(ids, vec![0, 1]);
}

#[test]
fn reduce_topics_auto_matches_python() {
    let m = fixture("bertopic/methods.json");
    let mut model = fitted(&m, true);
    let docs = shared_docs();
    model.reduce_topics(&refs(&docs), NrTopics::Auto, false).expect("reduce");
    let want = &m["reduce_auto"];
    assert_eq!(model.topics().expect("topics"), topics(&want["topics"]).as_slice());
    assert_main_matches("reduce auto", &model, &want["main"]);
}

#[test]
fn reduce_outliers_matches_python_for_each_strategy() {
    let m = fixture("bertopic/methods.json");
    let model = fitted(&m, false);
    let docs = shared_docs();
    let d = refs(&docs);
    let doc_topics = topics(&m["reduce_outliers"]["topics"]);

    let distributions = model
        .reduce_outliers(&d, &doc_topics, OutlierStrategy::Distributions(DistributionOptions::default()), 0.0)
        .expect("distributions");
    assert_eq!(distributions, topics(&m["reduce_outliers"]["distributions"]));

    let c_tf_idf = model.reduce_outliers(&d, &doc_topics, OutlierStrategy::CTfIdf, 0.05).expect("c-tf-idf");
    assert_eq!(c_tf_idf, topics(&m["reduce_outliers"]["c-tf-idf"]));

    let embeddings = model
        .reduce_outliers(&d, &doc_topics, OutlierStrategy::Embeddings(None), 0.0)
        .expect("embeddings");
    assert_eq!(embeddings, topics(&m["reduce_outliers"]["embeddings"]));
}

#[test]
fn reduce_outliers_refuses_the_probabilities_strategy() {
    let m = fixture("bertopic/methods.json");
    let model = fitted(&m, false);
    let docs = shared_docs();
    let d = refs(&docs);
    let doc_topics = topics(&m["reduce_outliers"]["topics"]);
    assert!(model.reduce_outliers(&d, &doc_topics, OutlierStrategy::Probabilities, 0.0).is_err());
}

#[test]
fn find_topics_matches_python() {
    let m = fixture("bertopic/methods.json");
    let model = fitted(&m, false);
    for (word, want) in m["find_topics"].as_object().expect("object") {
        let (found, sims) = model.find_topics(word, 5).expect("find");
        assert_eq!(found, topics(&want["topics"]), "topics for {word:?}");
        let expected = floats(&want["similarity"]);
        for (i, (e, a)) in expected.iter().zip(&sims).enumerate() {
            assert_close(&format!("similarity {i} for {word:?}"), *e, *a, 1e-5);
        }
    }
}

#[test]
fn transform_matches_python_before_and_after_reduction() {
    let m = fixture("bertopic/methods.json");
    let words = strings(&fixture("shared/vocab_embeddings.json")["words"])[..25].to_vec();
    let all = bertopic_core::load_matrix_fixture("shared/vocab_embeddings.json", "embeddings").expect("word embeddings");
    let word_emb = all.select_rows(&(0..25).collect::<Vec<_>>());
    let mut model = fitted(&m, false);
    let (topics_now, probs) = model.transform(&refs(&words), Some(&word_emb)).expect("transform");
    assert_eq!(topics_now, topics(&m["transform"]["topics"]), "topics before reduction");
    let expected = floats(&m["transform"]["probabilities"]);
    let probs = probs.expect("probabilities");
    for (i, (e, a)) in expected.iter().zip(&probs).enumerate() {
        assert_close(&format!("probability {i}"), *e, *a, 1e-6);
    }

    let docs = shared_docs();
    model.reduce_topics(&refs(&docs), NrTopics::Fixed(4), false).expect("reduce");
    let (after, _) = model.transform(&refs(&words), Some(&word_emb)).expect("transform");
    assert_eq!(after, topics(&m["transform"]["topics_after_reduce_4"]), "topics after reduction");
}

#[test]
fn approximate_distribution_with_padding_matches_python() {
    let m = fixture("bertopic/methods.json");
    let model = fitted(&m, false);
    let docs = shared_docs();
    let opts = DistributionOptions { window: 3, stride: 2, min_similarity: 0.0, padding: true, ..DistributionOptions::default() };
    let got = model.approximate_distribution(&refs(&docs), &opts).expect("distribution");
    let expected = bertopic_matrix(&m["approximate_distribution_padded"]);
    assert_eq!((got.rows(), got.cols()), (expected.rows(), expected.cols()));
    for (i, (e, a)) in expected.data().iter().zip(got.data()).enumerate() {
        assert_close(&format!("entry {i}"), *e, *a, 1e-5);
    }
}

#[test]
fn update_topics_with_the_same_settings_keeps_the_words() {
    let m = fixture("bertopic/methods.json");
    let mut model = fitted(&m, false);
    let before = main_words(&model);
    let docs = shared_docs();
    model.update_topics(&refs(&docs), None, UpdateOptions::default()).expect("update");
    let after = main_words(&model);
    assert_eq!(before.len(), after.len());
    for ((t, a), (t2, b)) in before.iter().zip(&after) {
        assert_eq!(t, t2);
        assert_eq!(a.len(), b.len());
        for ((wa, sa), (wb, sb)) in a.iter().zip(b) {
            assert_eq!(wa, wb, "word of topic {t}");
            assert!((sa - sb).abs() <= 1e-6, "score of {wa} in topic {t}");
        }
    }
}

#[test]
fn update_topics_takes_a_new_word_count() {
    let m = fixture("bertopic/methods.json");
    let mut model = fitted(&m, false);
    let docs = shared_docs();
    let full = main_words(&model);
    model
        .update_topics(&refs(&docs), None, UpdateOptions { top_n_words: 3, ..UpdateOptions::default() })
        .expect("update");
    for (t, words) in main_words(&model) {
        assert_eq!(words.len(), 3, "topic {t}");
        let (_, before) = full.iter().find(|(id, _)| *id == t).expect("topic");
        let expected: Vec<(String, f64)> = before.iter().take(3).map(|(w, s)| (w.clone(), *s as f64)).collect();
        assert_same_ranking(&format!("top 3 of topic {t}"), &expected, &words);
    }
}

#[test]
fn document_info_names_the_topic_and_its_words() {
    let m = fixture("bertopic/methods.json");
    let model = fitted(&m, false);
    let docs = shared_docs();
    let info = model.get_document_info(&refs(&docs)).expect("info");
    let doc_topics = topics(&m["topics"]);
    for (row, t) in info.iter().zip(&doc_topics) {
        assert_eq!(row.topic, *t);
        let words = model.get_topic(*t).expect("fitted").expect("present");
        let joined = words.iter().map(|(w, _)| w.as_str()).collect::<Vec<_>>().join(" - ");
        assert_eq!(row.top_n_words, joined);
        assert!(row.name.starts_with(&format!("{t}_")));
    }
}

#[test]
fn reduce_topics_keeping_the_count_matches_python_keyword_vectors() {
    let m = fixture("bertopic/methods.json");
    let mut model = fitted(&m, false);
    let docs = shared_docs();
    model.reduce_topics(&refs(&docs), NrTopics::Fixed(20), false).expect("reduce");
    let want = &m["reduce_20"];
    assert_eq!(model.topics().expect("topics"), topics(&want["topics"]).as_slice());
    assert_main_matches("reduce 20", &model, &want["main"]);
    // No topics merge, so the vectors are rebuilt from the words' embeddings. Topic 3
    // has seven words tied for the tenth place, and which of them makes the top ten
    // follows numpy's sort order, so its vector can differ. Every other row must match.
    let expected = bertopic_matrix(&want["topic_embeddings"]);
    let got = model.topic_embeddings().expect("fitted").expect("embeddings");
    let tied_row = model.topic_ids().expect("ids").iter().position(|t| *t == 3).expect("topic 3");
    for r in (0..expected.rows()).filter(|r| *r != tied_row) {
        for (c, (e, a)) in expected.row(r).iter().zip(got.row(r)).enumerate() {
            assert_close(&format!("keyword embedding row {r} column {c}"), *e, *a, 1e-4);
        }
    }
}

#[test]
fn auto_reduction_joins_clusters_under_their_lowest_topic() {
    // Not a Python comparison: the Python HDBSCAN finds no clusters among these six
    // topic vectors, so this checks the merge with invented labels. Topics 0+1, 2+3 and
    // 4+5 are joined; sizes are 109, 33 and 24, so they are renumbered 0, 1 and 2.
    let m = fixture("bertopic/methods.json");
    let mut s = stages(&m, false);
    s.reduction_clusterer = Some(Box::new(FixedClusterer {
        fit: Prediction { topics: vec![0, 0, 1, 1, 2, 2], probabilities: None },
        predict: None,
    }));
    let docs = shared_docs();
    let mut model = BERTopic::new(s, Params::default());
    let (before, _) = model.fit_transform(&refs(&docs), Some(&shared_embeddings())).expect("fit");
    model.reduce_topics(&refs(&docs), NrTopics::Auto, false).expect("reduce");
    let map = |t: Topic| match t {
        -1 => -1,
        0 | 1 => 0,
        2 | 3 => 1,
        _ => 2,
    };
    let want: Vec<Topic> = before.iter().map(|t| map(*t)).collect();
    assert_eq!(model.topics().expect("topics"), want.as_slice());
    assert_eq!(model.topic_ids().expect("ids"), &[-1, 0, 1, 2]);
    let sizes = model.topic_sizes().expect("sizes");
    assert_eq!(sizes.values().copied().collect::<Vec<_>>(), vec![74, 109, 33, 24]);
    assert!(model.get_topic(0).expect("fitted").is_some());
}

#[test]
fn update_topics_with_new_assignments_relabels_the_words() {
    let m = fixture("bertopic/methods.json");
    let mut model = fitted(&m, false);
    let docs = shared_docs();
    let new: Vec<Topic> = topics(&m["topics"]).iter().map(|t| if *t == 1 { 0 } else { *t }).collect();
    model.update_topics(&refs(&docs), Some(&new), UpdateOptions::default()).expect("update");
    assert_eq!(model.topics().expect("topics"), new.as_slice());
    assert_eq!(model.topic_ids().expect("ids"), &[-1, 0, 2, 3, 4, 5]);
    assert!(model.get_topic(1).expect("fitted").is_none());
}
