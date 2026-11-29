//! Fixtures shared by the parity tests: the corpus from `fixtures/shared/`, a lookup
//! embedder over its embedding tables, and helpers to compare against the Python outputs
//! in `fixtures/bertopic-represent/`.
//!
//! The lookup embedder stands in for the embedding model. It answers the empty string
//! with zeros (BERTopic embeds the empty word that pads short candidate lists; that
//! embedding is not in the fixtures, and zeros keep it out of the top words, as in
//! `pipeline.json`), and a string of space-separated known words with the mean of their
//! embeddings (BERTopic's embedding of a topic's joined words; the same stand-in the
//! Python reference uses).

#![allow(dead_code)]

use std::collections::{BTreeMap, HashMap};

use bertopic_core::{Csr, Embedder, Error, Matrix, Result, Topic, TopicContext, TopicWords, load_fixture, load_matrix_fixture};
use serde_json::Value;

/// A lookup embedder over the documents and vocabulary of `fixtures/shared/`.
pub struct Lookup {
    table: HashMap<String, Vec<f32>>,
    dim: usize,
}

impl Lookup {
    fn one(&self, text: &str) -> Result<Vec<f32>> {
        if let Some(vector) = self.table.get(text) {
            return Ok(vector.clone());
        }
        if text.is_empty() {
            return Ok(vec![0.0; self.dim]);
        }
        let words: Vec<&str> = text.split(' ').collect();
        if words.len() > 1 && words.iter().all(|w| self.table.contains_key(*w)) {
            let mut sum = vec![0f64; self.dim];
            for word in &words {
                for (s, &v) in sum.iter_mut().zip(&self.table[*word]) {
                    *s += f64::from(v);
                }
            }
            return Ok(sum.iter().map(|s| (s / words.len() as f64) as f32).collect());
        }
        Err(Error::Other(format!("no embedding for {text:?}")))
    }
}

impl Embedder for Lookup {
    fn embed(&self, docs: &[&str]) -> Result<Matrix> {
        let rows = docs.iter().map(|d| self.one(d)).collect::<Result<Vec<_>>>()?;
        Matrix::from_rows(&rows)
    }

    fn dim(&self) -> usize {
        self.dim
    }
}

/// The corpus, its c-TF-IDF, the document and vocabulary embeddings, and the pipeline's
/// Python outputs.
pub struct Corpus {
    pub docs: Vec<String>,
    pub doc_topics: Vec<Topic>,
    pub topic_ids: Vec<Topic>,
    pub c_tf_idf: Csr,
    pub vocab: Vec<String>,
    pub doc_embeddings: Matrix,
    pub lookup: Lookup,
    pub pipeline: Value,
}

impl Corpus {
    pub fn load() -> Corpus {
        let pipeline: Value = load_fixture("shared/pipeline.json").unwrap();
        let docs: Vec<String> = serde_json::from_value(pipeline["docs"].clone()).unwrap();
        let doc_topics: Vec<Topic> = serde_json::from_value(pipeline["topics"].clone()).unwrap();
        let topic_ids: Vec<Topic> = serde_json::from_value(pipeline["topic_ids"].clone()).unwrap();
        let c_tf_idf: Csr = serde_json::from_value(pipeline["c_tf_idf"].clone()).unwrap();
        let vocab: Vec<String> = serde_json::from_value(pipeline["vocabulary"].clone()).unwrap();
        let doc_embeddings = load_matrix_fixture("shared/embeddings.json", "embeddings").unwrap();
        let word_embeddings = load_matrix_fixture("shared/vocab_embeddings.json", "embeddings").unwrap();
        let dim = doc_embeddings.cols();

        let mut table = HashMap::new();
        for (i, doc) in docs.iter().enumerate() {
            table.insert(doc.clone(), doc_embeddings.row(i).to_vec());
        }
        for (i, word) in vocab.iter().enumerate() {
            table.insert(word.clone(), word_embeddings.row(i).to_vec());
        }
        Corpus { docs, doc_topics, topic_ids, c_tf_idf, vocab, doc_embeddings, lookup: Lookup { table, dim }, pipeline }
    }

    /// Run `f` on a topic context over the corpus. With `precomputed`, the document
    /// embeddings are supplied, as they are when BERTopic is given `embeddings`.
    pub fn with_ctx<R>(&self, precomputed: bool, f: impl FnOnce(&TopicContext<'_>) -> R) -> R {
        let docs: Vec<&str> = self.docs.iter().map(String::as_str).collect();
        let ctx = TopicContext {
            docs: &docs,
            doc_topics: &self.doc_topics,
            topic_ids: &self.topic_ids,
            c_tf_idf: &self.c_tf_idf,
            vocabulary: &self.vocab,
            embedder: Some(&self.lookup),
            doc_embeddings: precomputed.then_some(&self.doc_embeddings),
        };
        f(&ctx)
    }

    /// Index of each vocabulary word.
    pub fn word_index(&self) -> HashMap<&str, usize> {
        self.vocab.iter().enumerate().map(|(i, w)| (w.as_str(), i)).collect()
    }
}

/// The fixture JSON at `rel` under `fixtures/`.
pub fn fixture(rel: &str) -> Value {
    load_fixture(rel).unwrap()
}

/// Topic id from a JSON object key.
pub fn topic_of(key: &str) -> Topic {
    key.parse().unwrap()
}

/// A JSON object of `topic -> [[word, score], ...]` as topic words.
pub fn topic_words_of(value: &Value) -> TopicWords {
    value
        .as_object()
        .unwrap()
        .iter()
        .map(|(k, list)| {
            let words = list
                .as_array()
                .unwrap()
                .iter()
                .map(|pair| (pair[0].as_str().unwrap().to_string(), pair[1].as_f64().unwrap() as f32))
                .collect();
            (topic_of(k), words)
        })
        .collect()
}

/// A JSON object of `topic -> [word, ...]` as candidate words.
pub fn candidates_of(value: &Value) -> BTreeMap<Topic, Vec<String>> {
    value
        .as_object()
        .unwrap()
        .iter()
        .map(|(k, list)| {
            let words = list.as_array().unwrap().iter().map(|w| w.as_str().unwrap().to_string()).collect();
            (topic_of(k), words)
        })
        .collect()
}

/// Assert that `got` has the words of `want` (a `topic -> [[word, score], ...]` object),
/// in the same order, with scores within `tol`.
pub fn assert_topic_words(got: &TopicWords, want: &Value, tol: f64, label: &str) {
    let want = topic_words_of(want);
    assert_eq!(got.keys().collect::<Vec<_>>(), want.keys().collect::<Vec<_>>(), "{label}: topics");
    for (topic, words) in got {
        let expected = &want[topic];
        let got_words: Vec<&str> = words.iter().map(|(w, _)| w.as_str()).collect();
        let want_words: Vec<&str> = expected.iter().map(|(w, _)| w.as_str()).collect();
        assert_eq!(got_words, want_words, "{label}: topic {topic} words");
        for ((word, score), (_, want_score)) in words.iter().zip(expected) {
            let diff = (f64::from(*score) - f64::from(*want_score)).abs();
            assert!(diff <= tol, "{label}: topic {topic} word {word}: score {score} vs {want_score}");
        }
    }
}
