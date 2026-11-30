//! Test doubles for the stage traits, built from the fixtures, and helpers for
//! comparing with the Python outputs.
//!
//! The doubles that return fixture values stand in for the real stages, so the
//! pipeline is checked on its own; the counting and weighting doubles follow scikit-learn's and
//! BERTopic's definitions, and the tests check them against the fixtures too.

#![allow(dead_code)]

use std::collections::{BTreeMap, HashMap};

use bertopic::default_tokenize;
use bertopic::{Clusterer, Csr, Embedder, Error, Matrix, Prediction, Reducer, Result, Topic, Vectorizer, Weighting};
use super::{fixtures_dir, load_fixture, load_matrix_fixture, matrix_from_fixture};
use serde_json::Value;

/// A fixture JSON file under `fixtures/`, parsed.
pub fn fixture(rel: &str) -> Value {
    load_fixture(rel).unwrap_or_else(|e| panic!("{rel}: {e}"))
}

/// A matrix stored in a `fixtures/bertopic/` JSON value.
pub fn bertopic_matrix(value: &Value) -> Matrix {
    matrix_from_fixture(value, &fixtures_dir().join("bertopic")).expect("matrix fixture")
}

pub fn strings(value: &Value) -> Vec<String> {
    value.as_array().expect("array").iter().map(|v| v.as_str().expect("string").to_string()).collect()
}

pub fn topics(value: &Value) -> Vec<Topic> {
    value.as_array().expect("array").iter().map(|v| v.as_i64().expect("topic")).collect()
}

pub fn floats(value: &Value) -> Vec<f32> {
    value.as_array().expect("array").iter().map(|v| v.as_f64().expect("float") as f32).collect()
}

/// A `[[word, score], ...]` list, from the JSON.
pub fn word_scores(value: &Value) -> Vec<(String, f64)> {
    value
        .as_array()
        .expect("array")
        .iter()
        .map(|p| (p[0].as_str().expect("word").to_string(), p[1].as_f64().expect("score")))
        .collect()
}

/// The fixture's shared documents, in the order the embeddings are.
pub fn shared_docs() -> Vec<String> {
    strings(&fixture("shared/pipeline.json")["docs"])
}

/// Documents as the `&str` slices the pipeline takes.
pub fn refs(docs: &[String]) -> Vec<&str> {
    docs.iter().map(String::as_str).collect()
}

/// The shared document embeddings, one row per document.
pub fn shared_embeddings() -> Matrix {
    load_matrix_fixture("shared/embeddings.json", "embeddings").expect("embeddings")
}

/// Looks up the embedding of each text: a document from the shared embeddings, or a
/// vocabulary word from the shared word embeddings. No model runs.
pub struct LookupEmbedder {
    table: HashMap<String, Vec<f32>>,
    dim: usize,
}

impl LookupEmbedder {
    pub fn new() -> LookupEmbedder {
        let mut table = HashMap::new();
        let docs = shared_docs();
        let emb = shared_embeddings();
        for (i, d) in docs.iter().enumerate() {
            table.insert(d.clone(), emb.row(i).to_vec());
        }
        let words_json = fixture("shared/vocab_embeddings.json");
        let words = strings(&words_json["words"]);
        let word_emb = load_matrix_fixture("shared/vocab_embeddings.json", "embeddings").expect("word embeddings");
        for (i, w) in words.iter().enumerate() {
            table.insert(w.clone(), word_emb.row(i).to_vec());
        }
        LookupEmbedder { table, dim: emb.cols() }
    }
}

impl Embedder for LookupEmbedder {
    fn embed(&self, docs: &[&str]) -> Result<Matrix> {
        let mut data = Vec::with_capacity(docs.len() * self.dim);
        for d in docs {
            let row = self.table.get(*d).ok_or_else(|| Error::Other(format!("no embedding for {d:?}")))?;
            data.extend_from_slice(row);
        }
        Matrix::new(docs.len(), self.dim, data)
    }

    fn dim(&self) -> usize {
        self.dim
    }
}

/// Returns fixed reduced coordinates for the fitted documents and the held-out points.
pub struct FixedReducer {
    pub fit: Matrix,
    pub transform: Option<Matrix>,
}

impl Reducer for FixedReducer {
    fn fit_transform(&mut self, x: &Matrix) -> Result<Matrix> {
        assert_eq!(x.rows(), self.fit.rows(), "reducer fitted on a different number of rows");
        Ok(self.fit.clone())
    }

    fn transform(&self, _x: &Matrix) -> Result<Matrix> {
        self.transform.clone().ok_or_else(|| Error::Other("no transform fixture".to_string()))
    }
}

/// Returns fixed labels (and probabilities) for the fitted points, and fixed
/// approximate predictions for new ones.
pub struct FixedClusterer {
    pub fit: Prediction,
    pub predict: Option<Prediction>,
}

impl Clusterer for FixedClusterer {
    fn fit_predict(&mut self, _x: &Matrix) -> Result<Prediction> {
        Ok(self.fit.clone())
    }

    fn predict(&self, _x: &Matrix) -> Result<Prediction> {
        self.predict.clone().ok_or_else(|| Error::Other("no predict fixture".to_string()))
    }
}

/// scikit-learn's default CountVectorizer: lowercase, `\b\w\w+\b` tokens, the
/// vocabulary sorted, unknown words ignored once fitted.
pub fn count_tokens(doc: &str, index: &BTreeMap<String, usize>) -> Vec<usize> {
    default_tokenize(&doc.to_lowercase())
        .into_iter()
        .filter_map(|t| index.get(t).copied())
        .collect()
}

fn count_matrix(docs: &[&str], index: &BTreeMap<String, usize>) -> Csr {
    let mut indptr = vec![0];
    let mut indices = Vec::new();
    let mut values = Vec::new();
    for doc in docs {
        let mut counts: BTreeMap<usize, f64> = BTreeMap::new();
        for j in count_tokens(doc, index) {
            *counts.entry(j).or_insert(0.0) += 1.0;
        }
        for (j, v) in counts {
            indices.push(j);
            values.push(v);
        }
        indptr.push(indices.len());
    }
    Csr::new(docs.len(), index.len(), indptr, indices, values).expect("counts")
}

/// scikit-learn's default CountVectorizer, learning its vocabulary when fitted.
pub struct CountVectorizerDefault {
    vocab: Vec<String>,
    index: BTreeMap<String, usize>,
}

impl CountVectorizerDefault {
    pub fn new() -> CountVectorizerDefault {
        CountVectorizerDefault { vocab: Vec::new(), index: BTreeMap::new() }
    }
}

impl Vectorizer for CountVectorizerDefault {
    fn fit_transform(&mut self, docs: &[&str]) -> Result<Csr> {
        let mut words: Vec<String> = docs
            .iter()
            .flat_map(|d| default_tokenize(&d.to_lowercase()).into_iter().map(str::to_string).collect::<Vec<_>>())
            .collect();
        words.sort();
        words.dedup();
        self.index = words.iter().cloned().enumerate().map(|(i, w)| (w, i)).collect();
        self.vocab = words;
        Ok(count_matrix(docs, &self.index))
    }

    fn transform(&self, docs: &[&str]) -> Result<Csr> {
        Ok(count_matrix(docs, &self.index))
    }

    fn vocabulary(&self) -> &[String] {
        &self.vocab
    }
}

/// A vectorizer whose fitted counts and vocabulary are the fixture's. Later counts
/// use the fixture vocabulary, as the fitted vectorizer would.
pub struct FixtureVectorizer {
    vocab: Vec<String>,
    index: BTreeMap<String, usize>,
    fit_counts: Csr,
}

impl FixtureVectorizer {
    pub fn new(vocab: Vec<String>, fit_counts: Csr) -> FixtureVectorizer {
        let index = vocab.iter().cloned().enumerate().map(|(i, w)| (w, i)).collect();
        FixtureVectorizer { vocab, index, fit_counts }
    }
}

impl Vectorizer for FixtureVectorizer {
    fn fit_transform(&mut self, _docs: &[&str]) -> Result<Csr> {
        Ok(self.fit_counts.clone())
    }

    fn transform(&self, docs: &[&str]) -> Result<Csr> {
        Ok(count_matrix(docs, &self.index))
    }

    fn vocabulary(&self) -> &[String] {
        &self.vocab
    }
}

/// Row-normalise to sum one (scikit-learn's `normalize(norm="l1")`), then scale each
/// column by its idf.
fn weight(counts: &Csr, idf: &[f64]) -> Csr {
    let mut indptr = vec![0];
    let mut indices = Vec::new();
    let mut values = Vec::new();
    for r in 0..counts.rows() {
        let (idx, val) = counts.row(r);
        let total: f64 = val.iter().map(|v| v.abs()).sum();
        for (&j, &v) in idx.iter().zip(val) {
            let x = if total > 0.0 { v / total } else { v } * idf[j];
            if x != 0.0 {
                indices.push(j);
                values.push(x);
            }
        }
        indptr.push(indices.len());
    }
    Csr::new(counts.rows(), counts.cols(), indptr, indices, values).expect("weights")
}

/// BERTopic's `ClassTfidfTransformer` with its defaults: `idf = log(avg / df + 1)`
/// with `avg` the integer mean number of words per class.
pub fn class_idf(counts: &Csr) -> Vec<f64> {
    let mut df = vec![0f64; counts.cols()];
    let mut row_sums = Vec::new();
    for r in 0..counts.rows() {
        let (idx, val) = counts.row(r);
        row_sums.push(val.iter().sum::<f64>());
        for (&j, &v) in idx.iter().zip(val) {
            df[j] += v;
        }
    }
    let avg = (row_sums.iter().sum::<f64>() / row_sums.len() as f64).trunc();
    df.iter().map(|d| if *d > 0.0 { (avg / d + 1.0).ln() } else { 0.0 }).collect()
}

/// The c-TF-IDF weighting, fitted on the counts it is given.
pub struct ClassTfidf {
    idf: Vec<f64>,
}

impl ClassTfidf {
    pub fn new() -> ClassTfidf {
        ClassTfidf { idf: Vec::new() }
    }
}

impl Weighting for ClassTfidf {
    fn fit_transform(&mut self, counts: &Csr) -> Result<Csr> {
        self.idf = class_idf(counts);
        Ok(weight(counts, &self.idf))
    }

    fn transform(&self, counts: &Csr) -> Result<Csr> {
        Ok(weight(counts, &self.idf))
    }
}

/// A weighting whose fitted output is the fixture's c-TF-IDF. Its idf is recovered from
/// that output and the counts (`c[t, j] = tf[t, j] * idf[j]`), so later transforms
/// follow the same weights.
pub struct FixtureWeighting {
    c_tf_idf: Csr,
    idf: Vec<f64>,
}

impl FixtureWeighting {
    pub fn new(c_tf_idf: Csr, counts: &Csr) -> FixtureWeighting {
        let mut idf = vec![0f64; counts.cols()];
        let mut seen = vec![false; counts.cols()];
        for r in 0..counts.rows() {
            let (idx, val) = counts.row(r);
            let total: f64 = val.iter().sum();
            for (&j, &v) in idx.iter().zip(val) {
                if !seen[j] {
                    seen[j] = true;
                    idf[j] = c_tf_idf.get(r, j) * total / v;
                }
            }
        }
        FixtureWeighting { c_tf_idf, idf }
    }
}

impl Weighting for FixtureWeighting {
    fn fit_transform(&mut self, _counts: &Csr) -> Result<Csr> {
        Ok(self.c_tf_idf.clone())
    }

    fn transform(&self, counts: &Csr) -> Result<Csr> {
        Ok(weight(counts, &self.idf))
    }
}

/// Assert that `actual` ranks the same words as `expected`, best first. Scores must
/// agree; words must agree within each run of equal scores, since BERTopic's order
/// among exact ties comes from numpy's sort and is not reproduced. A run that reaches
/// the end of the list may be cut at the boundary, so its words are not compared.
pub fn assert_same_ranking(label: &str, expected: &[(String, f64)], actual: &[(String, f32)]) {
    assert_eq!(expected.len(), actual.len(), "{label}: lengths differ");
    for (i, ((_, e), (_, a))) in expected.iter().zip(actual).enumerate() {
        assert!((e - *a as f64).abs() <= 1e-6, "{label}: score {i}: expected {e}, got {a}");
    }
    let n = expected.len();
    let mut start = 0;
    while start < n {
        let mut end = start + 1;
        while end < n && (expected[end].1 - expected[start].1).abs() <= 1e-9 {
            end += 1;
        }
        if end < n {
            let mut want: Vec<&str> = expected[start..end].iter().map(|(w, _)| w.as_str()).collect();
            let mut got: Vec<&str> = actual[start..end].iter().map(|(w, _)| w.as_str()).collect();
            want.sort();
            got.sort();
            assert_eq!(want, got, "{label}: words in the tie at {start}..{end}");
        }
        start = end;
    }
}

/// Assert that two representative-document lists hold the same documents.
pub fn assert_same_docs(label: &str, expected: &[String], actual: &[String]) {
    let mut e = expected.to_vec();
    let mut a = actual.to_vec();
    e.sort();
    a.sort();
    assert_eq!(e, a, "{label}");
}

/// Assert two floats agree to `tol`.
pub fn assert_close(label: &str, expected: f32, actual: f32, tol: f32) {
    assert!((expected - actual).abs() <= tol, "{label}: expected {expected}, got {actual}");
}

/// The fixture's per-topic word lists, keyed by topic id.
pub fn topic_words_fixture(value: &Value) -> BTreeMap<Topic, Vec<(String, f64)>> {
    value
        .as_object()
        .expect("object")
        .iter()
        .map(|(k, v)| (k.parse().expect("topic id"), word_scores(v)))
        .collect()
}
