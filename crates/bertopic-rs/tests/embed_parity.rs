//! Parity with the Python reference: `sentence-transformers/all-MiniLM-L6-v2` run by
//! sentence-transformers 6.3 (`fixtures/shared/`, written by `pyref/make_shared.py`).
//!
//! These tests load the model from the Hugging Face cache (downloading it if it is not
//! there), so each run takes about 90 MB of weights in memory.

mod common;

use std::sync::OnceLock;
use std::time::Instant;

use bertopic::backend::{SentenceTransformer, cpu_device};
use bertopic::{Embedder, Matrix};
use common::{load_fixture, load_matrix_fixture};

const REPO: &str = "sentence-transformers/all-MiniLM-L6-v2";

/// The model, loaded once for all the tests in this file.
fn model() -> &'static SentenceTransformer {
    static MODEL: OnceLock<SentenceTransformer> = OnceLock::new();
    MODEL.get_or_init(|| SentenceTransformer::from_hub(REPO, &cpu_device()).expect("loading all-MiniLM-L6-v2"))
}

fn strings(fixture: &serde_json::Value, key: &str) -> Vec<String> {
    fixture[key]
        .as_array()
        .unwrap_or_else(|| panic!("fixture has no {key} list"))
        .iter()
        .map(|s| s.as_str().expect("string").to_string())
        .collect()
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot: f64 = a.iter().zip(b).map(|(x, y)| f64::from(*x) * f64::from(*y)).sum();
    let na: f64 = a.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    let nb: f64 = b.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    dot / (na * nb)
}

/// Check every row of `got` against `want`: the worst cosine must reach `min_cos`.
/// Prints the worst cosine and the largest absolute difference.
fn assert_rows_match(what: &str, got: &Matrix, want: &Matrix, min_cos: f64) {
    assert_eq!((got.rows(), got.cols()), (want.rows(), want.cols()), "{what}: shape");
    let (mut worst, mut worst_row, mut max_abs) = (f64::INFINITY, 0, 0f32);
    for i in 0..got.rows() {
        let c = cosine(got.row(i), want.row(i));
        if c < worst {
            (worst, worst_row) = (c, i);
        }
        for (a, b) in got.row(i).iter().zip(want.row(i)) {
            max_abs = max_abs.max((a - b).abs());
        }
    }
    eprintln!("{what}: {} rows, min cosine {worst:.8} (row {worst_row}), max abs diff {max_abs:.2e}", got.rows());
    assert!(worst >= min_cos, "{what}: row {worst_row} has cosine {worst:.8}, below {min_cos}");
}

#[test]
fn documents_match_python_embeddings() {
    let fixture: serde_json::Value = load_fixture("shared/embeddings.json").unwrap();
    let docs = strings(&fixture, "docs");
    let refs: Vec<&str> = docs.iter().map(String::as_str).collect();
    assert_eq!(refs.len(), 240);
    let want = load_matrix_fixture("shared/embeddings.json", "embeddings").unwrap();

    let start = Instant::now();
    let got = model().embed(&refs).unwrap();
    eprintln!("embedded {} documents in {:.3}s", refs.len(), start.elapsed().as_secs_f64());

    assert_rows_match("documents", &got, &want, 0.9999);
}

#[test]
fn vocabulary_words_match_python_embeddings() {
    let fixture: serde_json::Value = load_fixture("shared/vocab_embeddings.json").unwrap();
    let words = strings(&fixture, "words");
    let want = load_matrix_fixture("shared/vocab_embeddings.json", "embeddings").unwrap();
    assert_eq!(words.len(), want.rows());

    // Every 10th word: a spread of the 1068 vocabulary entries, numbers and all.
    let sample: Vec<usize> = (0..words.len()).step_by(10).collect();
    let texts: Vec<&str> = sample.iter().map(|&i| words[i].as_str()).collect();
    let got = model().embed(&texts).unwrap();

    assert_rows_match("vocabulary sample", &got, &want.select_rows(&sample), 0.9999);
}

#[test]
fn unit_length_rows() {
    // sentence-transformers' Normalize module runs for this model, so every output
    // row has length 1; the fixture was written with normalize_embeddings=False.
    let fixture: serde_json::Value = load_fixture("shared/embeddings.json").unwrap();
    let docs = strings(&fixture, "docs");
    let refs: Vec<&str> = docs.iter().map(String::as_str).collect();
    let want = load_matrix_fixture("shared/embeddings.json", "embeddings").unwrap();
    let got = model().embed(&refs[..20]).unwrap();
    for m in [&want, &got] {
        for row in m.iter_rows().take(20) {
            let norm: f32 = row.iter().map(|v| v * v).sum::<f32>().sqrt();
            assert!((norm - 1.0).abs() < 1e-4, "row norm {norm}");
        }
    }
}

#[test]
fn padding_does_not_change_a_document_embedding() {
    // Embed one document alone, then inside a batch whose other documents are longer, so
    // it is padded. The attention mask must make the two identical.
    let fixture: serde_json::Value = load_fixture("shared/embeddings.json").unwrap();
    let docs = strings(&fixture, "docs");
    let refs: Vec<&str> = docs.iter().map(String::as_str).collect();
    let alone = model().embed(&refs[..1]).unwrap();
    let batch = model().embed(&refs[..40]).unwrap();
    let mut worst = 0f32;
    for (a, b) in alone.row(0).iter().zip(batch.row(0)) {
        worst = worst.max((a - b).abs());
    }
    eprintln!("padding: max abs diff alone vs batched {worst:.2e}");
    assert!(worst < 1e-5, "padding changed the embedding by {worst}");
}

#[test]
fn empty_and_overlong_inputs() {
    let m = model();
    assert_eq!(m.max_seq_length(), 256, "all-MiniLM-L6-v2 truncates at 256 tokens");
    let none = m.embed(&[]).unwrap();
    assert_eq!((none.rows(), none.cols()), (0, 384));

    // Far past 256 tokens: truncated, not an error, and still a unit vector.
    let long = "word ".repeat(3000);
    let v = m.embed(&[long.as_str(), ""]).unwrap();
    assert_eq!(v.rows(), 2);
    let norm: f32 = v.row(0).iter().map(|x| x * x).sum::<f32>().sqrt();
    assert!((norm - 1.0).abs() < 1e-4, "norm {norm}");
}
