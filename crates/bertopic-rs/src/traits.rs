//! The stage traits. BERTopic is a pipeline of swappable stages: embed documents,
//! reduce the embeddings, cluster them, count each cluster's words, weight those counts
//! with class-based TF-IDF, and refine each topic's words with representation models.
//! Each stage is a trait here; the modules of this crate implement them, and
//! [`BERTopic`](crate::BERTopic) wires them together.

use std::collections::BTreeMap;

use crate::{Csr, Matrix, Prediction, Result, Topic};

/// Documents to vectors. BERTopic's default is sentence-transformers'
/// all-MiniLM-L6-v2.
pub trait Embedder {
    /// One row per document, in order, each `dim()` wide.
    fn embed(&self, docs: &[&str]) -> Result<Matrix>;
    /// Width of the vectors `embed` returns.
    fn dim(&self) -> usize;
}

/// Dimensionality reduction (UMAP by default).
pub trait Reducer {
    /// Fit on `x` (one row per document) and return its reduced rows.
    fn fit_transform(&mut self, x: &Matrix) -> Result<Matrix>;
    /// Place new points in the fitted space.
    fn transform(&self, x: &Matrix) -> Result<Matrix>;
}

/// Clustering (HDBSCAN by default). Outliers get `OUTLIER`.
pub trait Clusterer {
    /// Fit on `x` (one row per document) and return each row's cluster.
    fn fit_predict(&mut self, x: &Matrix) -> Result<Prediction>;
    /// Assign new points to the fitted clusters (HDBSCAN's `approximate_predict`).
    fn predict(&self, x: &Matrix) -> Result<Prediction>;
}

/// Documents to term counts (scikit-learn's CountVectorizer by default).
pub trait Vectorizer {
    /// Learn the vocabulary from `docs` and return their counts (docs x vocabulary).
    fn fit_transform(&mut self, docs: &[&str]) -> Result<Csr>;
    /// Counts of `docs` over the fitted vocabulary.
    fn transform(&self, docs: &[&str]) -> Result<Csr>;
    /// The fitted vocabulary in column order.
    fn vocabulary(&self) -> &[String];
}

/// Term counts per topic to term weights per topic (class-based TF-IDF).
pub trait Weighting {
    /// Fit on per-topic counts (topics x vocabulary) and return their weights.
    fn fit_transform(&mut self, counts: &Csr) -> Result<Csr>;
    /// Weights of new per-topic counts, with what the fit learned (the idf).
    fn transform(&self, counts: &Csr) -> Result<Csr>;
}

/// Each topic's words with their scores, best first.
pub type TopicWords = BTreeMap<Topic, Vec<(String, f32)>>;

/// What a representation model may draw on once the topics are fitted.
pub struct TopicContext<'a> {
    /// The documents the model was fitted on.
    pub docs: &'a [&'a str],
    /// Topic of each document.
    pub doc_topics: &'a [Topic],
    /// The topic of each row of `c_tf_idf`, ascending (so the outlier topic first).
    pub topic_ids: &'a [Topic],
    /// Weighted terms per topic (topics x vocabulary).
    pub c_tf_idf: &'a Csr,
    /// The vectorizer's vocabulary: the column of each term in `c_tf_idf`.
    pub vocabulary: &'a [String],
    /// Each document's weighted terms (documents x vocabulary), from the same
    /// vectorizer and weighting as `c_tf_idf`, as BERTopic's
    /// `ctfidf_model.transform(vectorizer_model.transform(docs))`. A representation
    /// that needs them may rebuild them when this is `None`.
    pub doc_weights: Option<&'a Csr>,
    /// The model's embedder, when it has one, for embedding words and documents.
    pub embedder: Option<&'a dyn Embedder>,
    /// The document embeddings the model was fitted on, when it kept them.
    pub doc_embeddings: Option<&'a Matrix>,
}

/// Refines topic words (KeyBERTInspired, MaximalMarginalRelevance, ...). Gets the
/// current words (from c-TF-IDF or an earlier model in a chain) and returns new ones.
pub trait Representation {
    /// New words for each topic, given the fitted model's `ctx` and the `current` words.
    fn extract(&self, ctx: &TopicContext<'_>, current: &TopicWords) -> Result<TopicWords>;
}
