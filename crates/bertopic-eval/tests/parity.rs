//! Parity with gensim 4.4 and scikit-learn 1.9.1. The reference values are in
//! `fixtures/bertopic-eval/eval.json`, written by `pyref/bertopic-eval.py` from the
//! BERTopic run in `fixtures/shared/pipeline.json`.

use bertopic_core::Topic;
use bertopic_eval::{
    CoherenceModel, Measure, adjusted_rand_index, normalized_mutual_info, tokenize, topic_diversity,
};
use serde_json::Value;

/// A JSON fixture under the workspace's fixtures/ folder. (The old core crate's
/// `load_fixture` left bertopic-rs's public API when the crates were merged.)
fn load_fixture(rel: &str) -> serde_json::Result<Value> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures").join(rel);
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_str(&text)
}

/// The largest difference allowed between a Rust value and gensim's or scikit-learn's.
const TOL: f64 = 1e-6;

const ASPECTS: [&str; 3] = ["Main", "KeyBERT", "MMR"];

fn eval() -> Value {
    load_fixture("bertopic-eval/eval.json").unwrap()
}

fn pipeline() -> Value {
    load_fixture("shared/pipeline.json").unwrap()
}

fn meanings() -> Value {
    load_fixture("shared/meanings.json").unwrap()
}

/// A reference number from the fixture; JSON null stands for NaN.
fn reference(v: &Value) -> f64 {
    v.as_f64().unwrap_or(f64::NAN)
}

fn assert_close(what: &str, got: f64, expected: &Value) {
    let w = reference(expected);
    if w.is_nan() {
        assert!(got.is_nan(), "{what}: got {got}, want NaN");
    } else {
        assert!(
            (got - w).abs() <= TOL,
            "{what}: got {got}, want {w} (difference {})",
            (got - w).abs()
        );
    }
}

fn assert_close_all(what: &str, got: &[f64], expected: &Value) {
    let expected = expected.as_array().unwrap();
    assert_eq!(got.len(), expected.len(), "{what}: number of values");
    for (i, (g, w)) in got.iter().zip(expected).enumerate() {
        assert_close(&format!("{what}[{i}]"), *g, w);
    }
}

fn text_strings(v: &Value) -> Vec<Vec<String>> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|d| {
            d.as_array()
                .unwrap()
                .iter()
                .map(|w| w.as_str().unwrap().to_string())
                .collect()
        })
        .collect()
}

/// The top `topn` words of each topic (ids in `topic_ids` order) for an aspect.
fn aspect_topics(p: &Value, aspect: &str, topic_ids: &[Value], topn: usize) -> Vec<Vec<String>> {
    let words = &p["topic_words"][aspect];
    topic_ids
        .iter()
        .map(|t| {
            words[t.to_string()]
                .as_array()
                .unwrap()
                .iter()
                .take(topn)
                .map(|e| e[0].as_str().unwrap().to_string())
                .collect()
        })
        .collect()
}

fn measure_named(name: &str) -> Measure {
    match name {
        "u_mass" => Measure::UMass,
        "c_v" => Measure::CV,
        "c_npmi" => Measure::CNpmi,
        "c_uci" => Measure::CUci,
        other => panic!("unknown measure {other}"),
    }
}

#[test]
fn tokeniser_reproduces_count_vectorizer_on_the_240_docs() {
    let p = pipeline();
    let e = eval();
    let docs: Vec<&str> = p["docs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|d| d.as_str().unwrap())
        .collect();
    let texts = text_strings(&e["texts"]);
    assert_eq!(texts.len(), docs.len());
    for (i, (doc, want)) in docs.iter().zip(&texts).enumerate() {
        assert_eq!(&tokenize(doc), want, "doc {i}: {doc}");
    }
}

#[test]
fn coherence_matches_gensim_for_each_aspect_and_measure() {
    let e = eval();
    let p = pipeline();
    let texts = text_strings(&e["texts"]);
    for aspect in ASPECTS {
        let block = &e["pipeline"][aspect];
        let topic_ids = block["topic_ids"].as_array().unwrap();
        let topics = aspect_topics(&p, aspect, topic_ids, 10);
        assert_eq!(
            topics,
            text_strings(&block["topics"]),
            "{aspect}: topic words"
        );
        for measure in ["u_mass", "c_v", "c_npmi", "c_uci"] {
            let want = &block["coherence"][measure];
            let model = CoherenceModel::new(measure_named(measure));
            assert_eq!(
                model.window_size().map(|w| w as u64),
                want["window_size"].as_u64(),
                "{aspect} {measure}: window"
            );
            let got = model.per_topic(&texts, &topics).unwrap();
            assert_close_all(
                &format!("{aspect} {measure} per topic"),
                &got,
                &want["per_topic"],
            );
            assert_close(
                &format!("{aspect} {measure} coherence"),
                model.coherence(&texts, &topics).unwrap(),
                &want["coherence"],
            );
        }
    }
}

#[test]
fn synthetic_cases_match_gensim() {
    let e = eval();
    let syn = &e["synthetic"];
    let texts = text_strings(&syn["texts"]);
    let topics: Vec<Vec<String>> = syn["topics"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| {
            t.as_array()
                .unwrap()
                .iter()
                .map(|w| w.as_str().unwrap().to_string())
                .collect()
        })
        .collect();
    for case in syn["cases"].as_array().unwrap() {
        let measure = measure_named(case["measure"].as_str().unwrap());
        let mut model =
            CoherenceModel::new(measure).with_topn(case["topn"].as_u64().unwrap() as usize);
        if let Some(w) = case["window_size"].as_u64() {
            model = model.with_window_size(w as usize);
        }
        let name = format!(
            "synthetic {} window {} topn {}",
            measure.name(),
            case["window_size"],
            case["topn"]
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
        let got = model.per_topic(&texts, &topics).unwrap();
        assert_close_all(&format!("{name} per topic"), &got, &case["per_topic"]);
        assert_close(
            &format!("{name} coherence"),
            model.coherence(&texts, &topics).unwrap(),
            &case["coherence"],
        );
    }
}

#[test]
fn topic_diversity_matches_octis_on_each_aspect() {
    let e = eval();
    let p = pipeline();
    let topic_ids = e["pipeline"]["Main"]["topic_ids"]
        .as_array()
        .unwrap()
        .clone();
    for aspect in ASPECTS {
        let block = &e["pipeline"][aspect];
        let topics = aspect_topics(&p, aspect, &topic_ids, 10);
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
    let p = pipeline();
    let m = meanings();
    // Each corpus topic covers an English sentence and its paraphrase (120 each).
    let topic = m["topic"].as_array().unwrap();
    let truth: Vec<Topic> = topic
        .iter()
        .chain(topic.iter())
        .map(|t| t.as_i64().unwrap())
        .collect();
    let pred: Vec<Topic> = p["topics"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t.as_i64().unwrap())
        .collect();

    let all = &e["agreement"]["all_docs"];
    assert_close(
        "NMI, all docs",
        normalized_mutual_info(&truth, &pred).unwrap(),
        &all["nmi"],
    );
    assert_close(
        "ARI, all docs",
        adjusted_rand_index(&truth, &pred).unwrap(),
        &all["ari"],
    );

    let kept: Vec<usize> = (0..pred.len()).filter(|&i| pred[i] != -1).collect();
    let truth_k: Vec<Topic> = kept.iter().map(|&i| truth[i]).collect();
    let pred_k: Vec<Topic> = kept.iter().map(|&i| pred[i]).collect();
    let kept_ref = &e["agreement"]["without_outliers"];
    assert_close(
        "NMI, without outliers",
        normalized_mutual_info(&truth_k, &pred_k).unwrap(),
        &kept_ref["nmi"],
    );
    assert_close(
        "ARI, without outliers",
        adjusted_rand_index(&truth_k, &pred_k).unwrap(),
        &kept_ref["ari"],
    );
}

#[test]
fn agreement_matches_sklearn_on_small_cases() {
    let e = eval();
    for case in e["agreement_cases"].as_array().unwrap() {
        let t: Vec<Topic> = case["true"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_i64().unwrap())
            .collect();
        let p: Vec<Topic> = case["pred"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_i64().unwrap())
            .collect();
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
