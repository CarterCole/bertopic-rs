//! `CountVectorizer` against scikit-learn 1.9.1.
//!
//! The reference cases are in `fixtures/bertopic-ctfidf/countvectorizer.json` (the
//! meanings documents and each topic's joined documents, under the default settings
//! and each option) and `unicode.json` (awkward strings). Regenerate them with
//! `pyref/bertopic-ctfidf.py`.

mod common;

use std::collections::HashMap;

use bertopic::vectorizers::{Bound, CountVectorizer, StopWords};
use bertopic::{Csr, Vectorizer};
use common::load_fixture;
use serde_json::Value;

/// The meanings documents (en then para, as BERTopic was fitted on them), and each
/// topic's documents joined with spaces, in `topic_ids` order.
fn meaning_sources() -> (Vec<String>, Vec<String>) {
    let p: Value = load_fixture("shared/pipeline.json").unwrap();
    let docs: Vec<String> = serde_json::from_value(p["docs"].clone()).unwrap();
    let topics: Vec<i64> = serde_json::from_value(p["topics"].clone()).unwrap();
    let ids: Vec<i64> = serde_json::from_value(p["topic_ids"].clone()).unwrap();
    let joined = ids
        .iter()
        .map(|k| {
            docs.iter()
                .zip(&topics)
                .filter(|(_, t)| *t == k)
                .map(|(d, _)| d.as_str())
                .collect::<Vec<_>>()
                .join(" ")
        })
        .collect();
    (docs, joined)
}

fn bound(v: &Value) -> Bound {
    match v.as_u64() {
        Some(n) => Bound::Count(n as usize),
        None => Bound::Fraction(v.as_f64().expect("min_df/max_df is a number")),
    }
}

/// A vectorizer with the settings a fixture case records. An integer is a count of
/// documents and a float a fraction, as in Python.
fn vectorizer(params: &Value) -> CountVectorizer {
    let mut cv = CountVectorizer::default();
    if let Some(b) = params.get("lowercase") {
        cv.lowercase = b.as_bool().unwrap();
    }
    if let Some(r) = params.get("ngram_range") {
        cv.ngram_range = (
            r[0].as_u64().unwrap() as usize,
            r[1].as_u64().unwrap() as usize,
        );
    }
    if params.get("stop_words").and_then(Value::as_str) == Some("english") {
        cv.stop_words = StopWords::English;
    }
    if let Some(v) = params.get("min_df") {
        cv.min_df = bound(v);
    }
    if let Some(v) = params.get("max_df") {
        cv.max_df = bound(v);
    }
    cv.max_features = params
        .get("max_features")
        .map(|v| v.as_u64().unwrap() as usize);
    cv
}

/// Total count of each column (term) over all rows.
fn column_totals(m: &Csr) -> Vec<f64> {
    let mut t = vec![0.0; m.cols()];
    for i in 0..m.rows() {
        let (idx, vals) = m.row(i);
        for (&j, &v) in idx.iter().zip(vals) {
            t[j] += v;
        }
    }
    t
}

/// Each shared term's count in every document.
fn columns_by_term(vocab: &[String], m: &Csr) -> HashMap<String, Vec<f64>> {
    let dense = m.to_dense();
    vocab
        .iter()
        .enumerate()
        .map(|(j, t)| (t.clone(), dense.iter().map(|row| row[j]).collect()))
        .collect()
}

/// A `max_features` cut that falls on a tie. scikit-learn's choice among the tied
/// terms comes from an unstable argsort, which this crate does not reproduce. So
/// check the part that is defined: both selections are the k most frequent terms,
/// they differ only among terms tied at the cut, and shared terms have equal counts.
fn check_tied_cut(
    name: &str,
    params: &Value,
    docs: &[&str],
    ours: (&[String], &Csr),
    theirs: (&[String], &Csr),
) {
    let k = params["max_features"].as_u64().unwrap() as usize;
    assert_eq!(ours.0.len(), k, "{name}: our vocabulary size");
    assert_eq!(theirs.0.len(), k, "{name}: scikit-learn's vocabulary size");

    let mut uncut_params = params.clone();
    uncut_params.as_object_mut().unwrap().remove("max_features");
    let mut uncut = vectorizer(&uncut_params);
    let all = uncut.fit_transform(docs).unwrap();
    let total: HashMap<String, f64> = uncut
        .vocabulary()
        .iter()
        .cloned()
        .zip(column_totals(&all))
        .collect();

    for (label, vocab) in [("ours", ours.0), ("scikit-learn", theirs.0)] {
        let kept_min = vocab.iter().map(|t| total[t]).fold(f64::INFINITY, f64::min);
        let excluded_max = uncut
            .vocabulary()
            .iter()
            .filter(|t| !vocab.contains(t))
            .map(|t| total[t])
            .fold(f64::NEG_INFINITY, f64::max);
        assert!(
            kept_min >= excluded_max,
            "{name}: {label} keeps a less frequent term than it drops"
        );
    }

    let cut = theirs
        .0
        .iter()
        .map(|t| total[t])
        .fold(f64::INFINITY, f64::min);
    for t in ours.0.iter().filter(|t| !theirs.0.contains(t)) {
        assert_eq!(
            total[t], cut,
            "{name}: {t} differs from scikit-learn but is not tied at the cut"
        );
    }
    for t in theirs.0.iter().filter(|t| !ours.0.contains(t)) {
        assert_eq!(
            total[t], cut,
            "{name}: {t} differs from scikit-learn but is not tied at the cut"
        );
    }

    let ours_cols = columns_by_term(ours.0, ours.1);
    let theirs_cols = columns_by_term(theirs.0, theirs.1);
    for (t, col) in &ours_cols {
        if let Some(theirs_col) = theirs_cols.get(t) {
            assert_eq!(col, theirs_col, "{name}: counts of shared term {t}");
        }
    }
}

fn check_case(case: &Value, docs: &[&str]) {
    let name = case["name"].as_str().unwrap();
    let params = &case["params"];
    let mut cv = vectorizer(params);
    let got = cv.fit_transform(docs).unwrap();
    let want_vocab: Vec<String> = serde_json::from_value(case["vocabulary"].clone()).unwrap();
    let want: Csr = serde_json::from_value(case["counts"].clone()).unwrap();
    if case["tie_at_max_features_cut"] == Value::Bool(true) {
        check_tied_cut(
            name,
            params,
            docs,
            (cv.vocabulary(), &got),
            (&want_vocab, &want),
        );
    } else {
        assert_eq!(cv.vocabulary(), want_vocab.as_slice(), "{name}: vocabulary");
        assert_eq!(got, want, "{name}: counts");
    }
}

#[test]
fn matches_scikit_learn_on_the_meanings_documents() {
    let (docs, _) = meaning_sources();
    let refs: Vec<&str> = docs.iter().map(String::as_str).collect();
    let fixture: Value = load_fixture("bertopic-ctfidf/countvectorizer.json").unwrap();
    let cases: Vec<&Value> = fixture["cases"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|c| c["source"] == "docs")
        .collect();
    assert_eq!(cases.len(), 13);
    for case in cases {
        check_case(case, &refs);
    }
}

#[test]
fn matches_scikit_learn_on_each_topic_joined() {
    let (_, joined) = meaning_sources();
    let refs: Vec<&str> = joined.iter().map(String::as_str).collect();
    let fixture: Value = load_fixture("bertopic-ctfidf/countvectorizer.json").unwrap();
    let cases: Vec<&Value> = fixture["cases"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|c| c["source"] == "topics")
        .collect();
    assert_eq!(cases.len(), 5);
    for case in cases {
        check_case(case, &refs);
    }
}

#[test]
fn matches_scikit_learn_on_unicode_strings() {
    let fixture: Value = load_fixture("bertopic-ctfidf/unicode.json").unwrap();
    let docs: Vec<String> = serde_json::from_value(fixture["docs"].clone()).unwrap();
    let refs: Vec<&str> = docs.iter().map(String::as_str).collect();
    let cases = fixture["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 4);
    for case in cases {
        check_case(case, &refs);
    }
}
