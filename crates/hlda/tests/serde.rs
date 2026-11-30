//! Saving and loading with the `serde` feature.
#![cfg(feature = "serde")]

use hlda::{Alpha, Corpus, Hlda, HldaParams, Init};
use serde_json::{Value, json};

fn fitted() -> Hlda {
    let docs = vec![
        vec!["ball", "goal", "team", "the", "goal"],
        vec!["goal", "team", "score", "the"],
        vec!["oven", "bread", "bake", "the"],
        vec!["bread", "flour", "bake", "the", "oven"],
        vec!["team", "bake", "the"],
        vec![],
    ];
    let params = HldaParams { depth: 3, alpha: vec![0.3, 0.2, 0.1].into(), iterations: 30, seed: 4, ..HldaParams::default() };
    Hlda::fit(&Corpus::from_tokens(&docs), &params).unwrap()
}

#[test]
fn a_model_round_trips_through_json() {
    let model = fitted();
    let text = serde_json::to_string(&model).unwrap();
    let loaded: Hlda = serde_json::from_str(&text).unwrap();
    assert_eq!(loaded.params(), model.params());
    assert_eq!(loaded.vocabulary(), model.vocabulary());
    assert_eq!(loaded.nodes(), model.nodes());
    assert_eq!(loaded.num_docs(), model.num_docs());
    for d in 0..model.num_docs() {
        assert_eq!(loaded.doc_path(d), model.doc_path(d));
        assert_eq!(loaded.doc_levels(d), model.doc_levels(d));
        assert_eq!(loaded.doc_words(d), model.doc_words(d));
    }
    // JSON may round the last bit of a float.
    assert_eq!(loaded.log_likelihood().len(), model.log_likelihood().len());
    for (a, b) in loaded.log_likelihood().iter().zip(model.log_likelihood()) {
        assert!((a - b).abs() <= 1e-12 * b.abs(), "{a} {b}");
    }
    assert_eq!(loaded.tree(4), model.tree(4));
}

#[test]
fn params_read_with_defaults_and_alpha_as_number_or_list() {
    let p: HldaParams = serde_json::from_value(json!({"depth": 3, "eta": 0.05})).unwrap();
    assert_eq!(p, HldaParams { depth: 3, eta: 0.05, ..HldaParams::default() });
    let p: HldaParams = serde_json::from_value(json!({"depth": 3, "alpha": [0.5, 0.1, 0.1], "init": "Random"})).unwrap();
    assert_eq!(p.alpha, Alpha::PerLevel(vec![0.5, 0.1, 0.1]));
    assert_eq!(p.init, Init::Random);
    let p: HldaParams = serde_json::from_value(json!({"alpha": 0.2})).unwrap();
    assert_eq!(p.alpha, Alpha::Symmetric(0.2));
    assert_eq!(serde_json::to_value(&p).unwrap()["alpha"], json!(0.2));
}

/// Loading `value` after `corrupt` changes it fails, naming the problem.
fn rejects(corrupt: impl FnOnce(&mut Value), expect: &str) {
    let mut value = serde_json::to_value(fitted()).unwrap();
    corrupt(&mut value);
    let err = serde_json::from_value::<Hlda>(value).unwrap_err().to_string();
    assert!(err.contains(expect), "{err}");
}

#[test]
fn an_inconsistent_model_is_rejected() {
    rejects(|v| v["doc_paths"][0][2] = json!(999), "isn't a root-to-leaf path");
    rejects(|v| v["doc_paths"][0].as_array_mut().unwrap().pop().map(drop).unwrap(), "isn't a root-to-leaf path");
    rejects(|v| v["doc_levels"][0][0] = json!(3), "out of range");
    rejects(|v| v["doc_words"][0][0] = json!(99), "out of range");
    rejects(|v| v["doc_paths"].as_array_mut().unwrap().pop().map(drop).unwrap(), "6 documents but 5 paths");
    rejects(|v| v["nodes"][0]["num_docs"] = json!(5), "counts don't match");
    // The root's most frequent word, relabelled as another word.
    rejects(
        |v| {
            let w = v["nodes"][0]["word_counts"][0][0].as_u64().unwrap();
            v["nodes"][0]["word_counts"][0][0] = json!((w + 1) % 9);
        },
        "counts don't match",
    );
    rejects(|v| v["nodes"][0]["word_counts"][0][1] = json!(0), "out of order");
    rejects(|v| v["nodes"][1]["parent"] = Value::Null, "a child that isn't its own");
    rejects(|v| v["nodes"][0]["children"] = json!([]), "parent");
    rejects(|v| v["params"]["depth"] = json!(1), "depth must be");
    rejects(|v| v["vocabulary"] = json!([]), "vocabulary");
}
