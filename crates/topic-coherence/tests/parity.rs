//! Parity with gensim 4.4 and scikit-learn 1.9.1. The reference values are in the
//! repository's `fixtures/topic-coherence/eval.json`, written by
//! `pyref/topic-coherence.py` from a BERTopic run on 240 documents. The fixture holds
//! everything these tests read. It is not in the published crate, so neither is this
//! file.

use std::path::Path;

use serde_json::Value;
use topic_coherence::{
    CoherenceModel, Corpus, Measure, adjusted_rand_index, normalized_mutual_info, tokenize,
    topic_diversity,
};

/// The largest difference allowed between a Rust value and gensim's or scikit-learn's.
const TOL: f64 = 1e-6;

const ASPECTS: [&str; 3] = ["Main", "KeyBERT", "MMR"];

fn eval() -> Value {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/topic-coherence/eval.json");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_str(&text).unwrap()
}

/// A reference number from the fixture; JSON null stands for NaN.
fn reference(v: &Value) -> f64 {
    v.as_f64().unwrap_or(f64::NAN)
}

/// Check `got` against the reference and return the absolute difference (0 for NaN).
fn assert_close(what: &str, got: f64, expected: &Value) -> f64 {
    let w = reference(expected);
    if w.is_nan() {
        assert!(got.is_nan(), "{what}: got {got}, want NaN");
        return 0.0;
    }
    let diff = (got - w).abs();
    assert!(
        diff <= TOL,
        "{what}: got {got}, want {w} (difference {diff})"
    );
    diff
}

fn assert_close_all(what: &str, got: &[f64], expected: &Value) -> f64 {
    let expected = expected.as_array().unwrap();
    assert_eq!(got.len(), expected.len(), "{what}: number of values");
    got.iter()
        .zip(expected)
        .enumerate()
        .map(|(i, (g, w))| assert_close(&format!("{what}[{i}]"), *g, w))
        .fold(0.0, f64::max)
}

fn strings(v: &Value) -> Vec<String> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|w| w.as_str().unwrap().to_string())
        .collect()
}

fn word_lists(v: &Value) -> Vec<Vec<String>> {
    v.as_array().unwrap().iter().map(strings).collect()
}

fn labels(v: &Value) -> Vec<i64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_i64().unwrap())
        .collect()
}

#[test]
fn tokeniser_reproduces_count_vectorizer_on_the_240_docs() {
    let e = eval();
    let docs = strings(&e["docs"]);
    let texts = word_lists(&e["texts"]);
    assert_eq!(docs.len(), 240);
    assert_eq!(texts.len(), docs.len());
    for (i, (doc, want)) in docs.iter().zip(&texts).enumerate() {
        assert_eq!(&tokenize(doc), want, "doc {i}: {doc}");
    }
}

#[test]
fn coherence_matches_gensim_for_each_aspect_and_measure() {
    let e = eval();
    // One corpus for all three topic sets and four measures.
    let corpus = Corpus::new(word_lists(&e["texts"]));
    let mut worst = 0.0f64;
    for aspect in ASPECTS {
        let block = &e["pipeline"][aspect];
        let topics = word_lists(&block["topics"]);
        for measure in Measure::ALL {
            let want = &block["coherence"][measure.name()];
            let model = CoherenceModel::new(&corpus, measure);
            assert_eq!(
                model.window_size().map(|w| w as u64),
                want["window_size"].as_u64(),
                "{aspect} {measure}: window"
            );
            let got = model.score(&topics).unwrap();
            let what = format!("{aspect} {measure}");
            worst = worst.max(assert_close_all(
                &format!("{what} per topic"),
                &got.per_topic,
                &want["per_topic"],
            ));
            worst = worst.max(assert_close(
                &format!("{what} coherence"),
                got.mean,
                &want["coherence"],
            ));
        }
    }
    println!("largest difference from gensim on the 240 docs: {worst:e}");
}

#[test]
fn synthetic_cases_match_gensim() {
    let e = eval();
    let syn = &e["synthetic"];
    let corpus = Corpus::new(word_lists(&syn["texts"]));
    let topics = word_lists(&syn["topics"]);
    let mut worst = 0.0f64;
    for case in syn["cases"].as_array().unwrap() {
        let measure: Measure = case["measure"].as_str().unwrap().parse().unwrap();
        let mut model = CoherenceModel::new(&corpus, measure)
            .with_topn(case["topn"].as_u64().unwrap() as usize);
        if let Some(w) = case["window_size"].as_u64() {
            model = model.with_window_size(w as usize);
        }
        let name = format!(
            "synthetic {measure} window {} topn {}",
            case["window_size"], case["topn"]
        );
        // The fixture's window is the one gensim used. For u_mass gensim stores an
        // explicit window but never reads it, so only the other measures are compared.
        if measure != Measure::UMass {
            assert_eq!(
                model.window_size().map(|w| w as u64),
                case["window_size"].as_u64(),
                "{name}: window"
            );
        }
        let got = model.score(&topics).unwrap();
        worst = worst.max(assert_close_all(
            &format!("{name} per topic"),
            &got.per_topic,
            &case["per_topic"],
        ));
        worst = worst.max(assert_close(
            &format!("{name} coherence"),
            got.mean,
            &case["coherence"],
        ));
    }
    println!("largest difference from gensim on the synthetic cases: {worst:e}");
}

#[test]
fn topic_diversity_matches_octis_on_each_aspect() {
    let e = eval();
    for aspect in ASPECTS {
        let block = &e["pipeline"][aspect];
        let topics = word_lists(&block["topics"]);
        let k = block["diversity"]["k"].as_u64().unwrap() as usize;
        assert_close(
            &format!("{aspect} diversity"),
            topic_diversity(&topics, k).unwrap(),
            &block["diversity"]["value"],
        );
    }
}

#[test]
fn agreement_matches_sklearn_on_the_bertopic_run() {
    let e = eval();
    // Each corpus topic covers an English sentence and its paraphrase (120 each).
    let truth = labels(&e["labels"]["true"]);
    let pred = labels(&e["labels"]["pred"]);
    assert_eq!(truth.len(), 240);

    let all = &e["agreement"]["all_docs"];
    let mut worst = assert_close(
        "NMI, all docs",
        normalized_mutual_info(&truth, &pred).unwrap(),
        &all["nmi"],
    );
    worst = worst.max(assert_close(
        "ARI, all docs",
        adjusted_rand_index(&truth, &pred).unwrap(),
        &all["ari"],
    ));

    let kept: Vec<usize> = (0..pred.len()).filter(|&i| pred[i] != -1).collect();
    let truth_k: Vec<i64> = kept.iter().map(|&i| truth[i]).collect();
    let pred_k: Vec<i64> = kept.iter().map(|&i| pred[i]).collect();
    let kept_ref = &e["agreement"]["without_outliers"];
    worst = worst.max(assert_close(
        "NMI, without outliers",
        normalized_mutual_info(&truth_k, &pred_k).unwrap(),
        &kept_ref["nmi"],
    ));
    worst = worst.max(assert_close(
        "ARI, without outliers",
        adjusted_rand_index(&truth_k, &pred_k).unwrap(),
        &kept_ref["ari"],
    ));
    println!("largest difference from scikit-learn on the BERTopic run: {worst:e}");
}

#[test]
fn agreement_matches_sklearn_on_small_cases() {
    let e = eval();
    for case in e["agreement_cases"].as_array().unwrap() {
        let t = labels(&case["true"]);
        let p = labels(&case["pred"]);
        assert_close(
            &format!("NMI {t:?} vs {p:?}"),
            normalized_mutual_info(&t, &p).unwrap(),
            &case["nmi"],
        );
        assert_close(
            &format!("ARI {t:?} vs {p:?}"),
            adjusted_rand_index(&t, &p).unwrap(),
            &case["ari"],
        );
    }
}
