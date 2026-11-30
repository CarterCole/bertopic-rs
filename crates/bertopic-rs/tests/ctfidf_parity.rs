//! Class-based TF-IDF against BERTopic 0.17.4.
//!
//! `counts_per_topic` and `c_tf_idf` in `fixtures/shared/pipeline.json` come from a
//! real BERTopic fit, and `fixtures/bertopic-ctfidf/ctfidf.json` holds BERTopic's own
//! `_c_tf_idf` for each option (bm25, reduced frequent words, seed words, seed topic
//! lists) on the same counts.

mod common;

use bertopic::vectorizers::{ClassTfidf, CountVectorizer, seed_multiplier};
use bertopic::{Csr, Vectorizer, Weighting};
use common::load_fixture;
use serde_json::Value;

const RTOL: f64 = 1e-9;

fn joined_topics() -> Vec<String> {
    let p: Value = load_fixture("shared/pipeline.json").unwrap();
    let docs: Vec<String> = serde_json::from_value(p["docs"].clone()).unwrap();
    let topics: Vec<i64> = serde_json::from_value(p["topics"].clone()).unwrap();
    let ids: Vec<i64> = serde_json::from_value(p["topic_ids"].clone()).unwrap();
    ids.iter()
        .map(|k| {
            docs.iter()
                .zip(&topics)
                .filter(|(_, t)| *t == k)
                .map(|(d, _)| d.as_str())
                .collect::<Vec<_>>()
                .join(" ")
        })
        .collect()
}

/// Entry-wise relative agreement, with exact zeros agreeing.
fn assert_close(name: &str, got: &Csr, want: &Csr) {
    assert_eq!(
        (got.rows(), got.cols()),
        (want.rows(), want.cols()),
        "{name}: shape"
    );
    let (g, w) = (got.to_dense(), want.to_dense());
    let mut worst: f64 = 0.0;
    for (gr, wr) in g.iter().zip(&w) {
        for (&x, &y) in gr.iter().zip(wr) {
            if x != y {
                let rel = (x - y).abs() / x.abs().max(y.abs());
                worst = worst.max(rel);
                assert!(rel <= RTOL, "{name}: {x} vs {y} (relative {rel:e})");
            }
        }
    }
    eprintln!("{name}: worst relative difference {worst:e}");
}

#[test]
fn counts_per_topic_are_reproduced_from_the_documents() {
    let p: Value = load_fixture("shared/pipeline.json").unwrap();
    let joined = joined_topics();
    let refs: Vec<&str> = joined.iter().map(String::as_str).collect();
    let counts = CountVectorizer::default().fit_transform(&refs).unwrap();
    let vocab: Vec<String> = serde_json::from_value(p["vocabulary"].clone()).unwrap();
    let mut cv = CountVectorizer::default();
    cv.fit_transform(&refs).unwrap();
    assert_eq!(cv.vocabulary(), vocab.as_slice());
    let want: Csr = serde_json::from_value(p["counts_per_topic"].clone()).unwrap();
    // Counts are integers, so the match is exact.
    assert_eq!(counts, want);
}

#[test]
fn c_tf_idf_is_reproduced_from_the_documents() {
    let p: Value = load_fixture("shared/pipeline.json").unwrap();
    let joined = joined_topics();
    let refs: Vec<&str> = joined.iter().map(String::as_str).collect();
    let counts = CountVectorizer::default().fit_transform(&refs).unwrap();
    let got = ClassTfidf::new().fit_transform(&counts).unwrap();
    let want: Csr = serde_json::from_value(p["c_tf_idf"].clone()).unwrap();
    assert_close("pipeline c_tf_idf", &got, &want);
}

#[test]
fn options_match_bertopic_c_tf_idf() {
    let fixture: Value = load_fixture("bertopic-ctfidf/ctfidf.json").unwrap();
    let p: Value = load_fixture("shared/pipeline.json").unwrap();
    let vocab: Vec<String> = serde_json::from_value(fixture["vocabulary"].clone()).unwrap();
    assert_eq!(
        vocab,
        serde_json::from_value::<Vec<String>>(p["vocabulary"].clone()).unwrap()
    );
    let counts: Csr = serde_json::from_value(fixture["counts"].clone()).unwrap();

    let variants = fixture["variants"].as_array().unwrap();
    assert_eq!(variants.len(), 9);
    for v in variants {
        let name = v["name"].as_str().unwrap();
        let kw = &v["ctfidf"];
        let seeds: Vec<&str> = kw
            .get("seed_words")
            .and_then(Value::as_array)
            .map(|a| a.iter().map(|s| s.as_str().unwrap()).collect())
            .unwrap_or_default();
        let topic_seeds: Vec<&str> = v["seed_topic_list"]
            .as_array()
            .map(|lists| {
                lists
                    .iter()
                    .flat_map(|l| l.as_array().unwrap())
                    .map(|s| s.as_str().unwrap())
                    .collect()
            })
            .unwrap_or_default();
        let mut ctfidf = ClassTfidf::new()
            .with_bm25_weighting(kw.get("bm25_weighting") == Some(&Value::Bool(true)))
            .with_reduce_frequent_words(
                kw.get("reduce_frequent_words") == Some(&Value::Bool(true)),
            );
        if !seeds.is_empty() || !topic_seeds.is_empty() {
            let mult = kw
                .get("seed_multiplier")
                .and_then(Value::as_f64)
                .unwrap_or(2.0);
            ctfidf = ctfidf.with_multiplier(seed_multiplier(&vocab, &seeds, mult, &topic_seeds));
        }
        let got = ctfidf.fit_transform(&counts).unwrap();
        let want: Csr = serde_json::from_value(v["c_tf_idf"].clone()).unwrap();
        assert_close(name, &got, &want);
    }
}

#[test]
fn seed_words_method_agrees_with_the_multiplier_vector() {
    let fixture: Value = load_fixture("bertopic-ctfidf/ctfidf.json").unwrap();
    let vocab: Vec<String> = serde_json::from_value(fixture["vocabulary"].clone()).unwrap();
    let counts: Csr = serde_json::from_value(fixture["counts"].clone()).unwrap();
    let seeds: Vec<String> = serde_json::from_value(fixture["seed_words"].clone()).unwrap();
    let seeds: Vec<&str> = seeds.iter().map(String::as_str).collect();
    let a = ClassTfidf::new()
        .with_seed_words(&vocab, &seeds, 2.0)
        .fit_transform(&counts)
        .unwrap();
    let b = ClassTfidf::new()
        .with_multiplier(seed_multiplier(&vocab, &seeds, 2.0, &[]))
        .fit_transform(&counts)
        .unwrap();
    assert_eq!(a, b);
}
