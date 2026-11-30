//! An unofficial Rust port of [BERTopic](https://github.com/MaartenGr/BERTopic) 0.17.4:
//! embed documents, reduce the embeddings, cluster them, and describe each cluster with
//! class-based TF-IDF over its words, giving bag-of-words topics grouped by meaning.
//!
//! The crate is laid out like the Python package. [`BERTopic`] (Python's
//! `bertopic.BERTopic`) holds one boxed stage per step and offers BERTopic's API:
//! [`BERTopic::fit_transform`] (with optional precomputed embeddings),
//! [`BERTopic::transform`], [`BERTopic::get_topic`], [`BERTopic::get_topic_info`],
//! [`BERTopic::get_document_info`], [`BERTopic::approximate_distribution`],
//! [`BERTopic::find_topics`], [`BERTopic::reduce_topics`],
//! [`BERTopic::reduce_outliers`], [`BERTopic::update_topics`] and
//! [`BERTopic::hierarchical_topics`]. The steps follow `bertopic/_bertopic.py`.
//!
//! Each step is a trait at the crate root, implemented in the module named after
//! BERTopic's:
//!
//! | Step | Trait | Module | Implementations |
//! |---|---|---|---|
//! | Embed documents | [`Embedder`] | [`backend`] | [`Precomputed`](backend::Precomputed); `SentenceTransformer` (feature `candle`) |
//! | Reduce dimensions | [`Reducer`] | [`dimensionality`] | `Umap` (feature `umap`); [`Pca`](dimensionality::Pca), [`Identity`](dimensionality::Identity) |
//! | Cluster | [`Clusterer`] | [`cluster`] | `Hdbscan` (feature `hdbscan`); [`KMeans`](cluster::KMeans), [`Fixed`](cluster::Fixed) |
//! | Count words per topic | [`Vectorizer`] | [`vectorizers`] | [`CountVectorizer`](vectorizers::CountVectorizer) |
//! | Weight the counts | [`Weighting`] | [`vectorizers`] | [`ClassTfidf`](vectorizers::ClassTfidf) |
//! | Refine topic words | [`Representation`] | [`representation`] | [`KeyBertInspired`](representation::KeyBertInspired), [`MaximalMarginalRelevance`](representation::MaximalMarginalRelevance), [`Chain`](representation::Chain) |
//!
//! The shared data types are here too: [`Matrix`] (dense, one row per document),
//! [`Csr`] (sparse counts and weights), [`Topic`] ids with [`OUTLIER`] for `-1`,
//! [`Prediction`], and the [`Error`] every stage returns.
//!
//! # Features
//!
//! | Feature | Default | Adds |
//! |---|---|---|
//! | `umap` | yes | `dimensionality::Umap`, on a vendored and patched rune-umap (rayon) |
//! | `hdbscan` | yes | `cluster::Hdbscan` and its condensed tree, on hdbscan-rs (ndarray) |
//! | `candle` | no | `backend::SentenceTransformer`: sentence-transformers models on candle, from a folder or the Hugging Face Hub |
//! | `metal` | no | `backend::metal_device`, to run the embedder on an Apple GPU (implies `candle`) |
//!
//! UMAP and HDBSCAN are BERTopic's defaults and required dependencies in Python, so they
//! are on by default here; turn them off with `default-features = false` to use only PCA,
//! k-means and the other light stages.
//!
//! # Example
//!
//! Topics from embeddings computed elsewhere, with stages that need no optional
//! feature. The crate's README shows the default UMAP and HDBSCAN stages.
//!
//! ```
//! use bertopic::cluster::KMeans;
//! use bertopic::dimensionality::Identity;
//! use bertopic::vectorizers::{ClassTfidf, CountVectorizer};
//! use bertopic::{BERTopic, Matrix, Params, RepresentationModel, Stages};
//!
//! let docs = [
//!     "the cat purred on the warm mat",
//!     "a kitten and a cat chased the mouse",
//!     "my cat sleeps all day",
//!     "the stock market fell sharply today",
//!     "investors sold shares as the market dropped",
//!     "bond prices rose while the stock market slid",
//! ];
//! // One embedding per document, from any model.
//! let embeddings = Matrix::from_rows(&[
//!     vec![1.0, 0.1], vec![0.9, 0.2], vec![1.0, 0.0],
//!     vec![0.1, 1.0], vec![0.0, 0.9], vec![0.2, 1.0],
//! ])?;
//! let stages = Stages {
//!     embedder: None,
//!     reducer: Box::new(Identity),
//!     clusterer: Box::new(KMeans::new(2)),
//!     vectorizer: Box::new(CountVectorizer::default()),
//!     weighting: Box::new(ClassTfidf::new()),
//!     reduction_clusterer: None,
//!     representation: RepresentationModel::default(),
//! };
//! let mut model = BERTopic::new(stages, Params::default());
//! let (topics, _) = model.fit_transform(&docs, Some(&embeddings))?;
//! assert_eq!(topics[0], topics[2]);
//! assert_ne!(topics[0], topics[3]);
//! let words = model.get_topic(topics[0])?.expect("a fitted topic");
//! assert_eq!(words[0].0, "cat");
//! # Ok::<(), bertopic::Error>(())
//! ```
//!
//! # Parity of the pipeline
//!
//! Each stage module documents its own parity with the Python package it ports. The
//! pipeline is checked against `fixtures/shared/pipeline.json` and `fixtures/bertopic/methods.json`
//! (Python fits on the 240 shared sentences, with test doubles standing in for the
//! stages): the topic of every document, the probabilities, `topic_info` (counts
//! and names), the main words, representative documents (as sets), the c-TF-IDF
//! matrices from scikit-learn's counts, `approximate_distribution` (with and without
//! padding), `transform` before and after reduction, `find_topics`, `reduce_topics` to
//! a fixed count (including the keyword vectors when the count does not shrink) and to
//! `"auto"` (where HDBSCAN found no clusters), and `reduce_outliers` with the
//! distribution, c-TF-IDF and embedding strategies, and the topic hierarchy: Ward's
//! merge distances, merge tree, merged-topic names, and the table and tree text
//! (`get_topic_tree`, which prints BERTopic's text for BERTopic's own table).
//!
//! # Differences from Python
//!
//! - Ties. Words with equal c-TF-IDF scores come out in column order, where BERTopic
//!   uses numpy's sort order. So the words in a tie, and which of them make the top
//!   `top_n_words`, can differ; the scores agree. Names and keyword vectors built from
//!   such a tie can differ for the same reason.
//! - Representative documents are listed by similarity, best first; BERTopic lists
//!   them in `argpartition` order. The sets agree, including the seeded sampling of up
//!   to 500 documents per topic.
//! - `approximate_distribution` splits windows with scikit-learn's default token
//!   pattern (`default_tokenize`), not the vectorizer's own tokenizer, and does not
//!   return token-level distributions (`calculate_tokens`).
//! - `update_topics` refits the vectorizer and weighting it has, rather than building
//!   new defaults, so a previous n-gram range or weighting setting stays unless a new
//!   stage is passed. It also keeps the topic embeddings and representative documents
//!   as they were, which is what BERTopic's code does in effect.
//! - Child placement in the hierarchy. BERTopic's `optimal_ordering=True` (scipy) is not
//!   the cheapest leaf order, so the table's children, and the tree text, differ in merge
//!   6. Measured with scipy's own functions on the fixture's matrix (the sum of distances
//!   between adjacent leaves): scipy's order costs 3.883230, the cheapest order of the
//!   tree costs 3.788121, and ours is that cheapest order, found by an exact dynamic
//!   program and checked against brute force. We keep ours. The distances, merges and
//!   names agree.
//! - `hierarchical_topics` takes no custom linkage or distance function, and needs topic
//!   ids `0..n` (outlier excluded). Tied merge distances keep their exact values, where
//!   BERTopic adds up to 1e-7 random noise to them.
//! - `reduce_outliers` with the distribution and c-TF-IDF strategies gives the topic id
//!   the best match has, where BERTopic gives its position; the two agree whenever the
//!   topic ids are contiguous, as they are after fitting or reducing.
//!
//! # Not supported yet
//!
//! - `calculate_probabilities` and the `"probabilities"` outlier strategy: both need
//!   each document's membership in every topic, which [`Clusterer`] does
//!   not provide. They return an error.
//! - `seed_topic_list`, zero-shot topics, guided and hierarchical topics,
//!   `topics_over_time`, `topics_per_class`, `merge_topics`, `delete_topics`, online
//!   `partial_fit`, persistence, and visualisation.
//! - `nr_topics = Auto` needs a reduction clusterer (HDBSCAN with `min_cluster_size = 2`)
//!   set in [`Stages`].
//! - `min_topic_size` is stored in [`Params`] for the caller's clusterer; it does not
//!   build one.

#![cfg_attr(docsrs, feature(doc_cfg))]
#![warn(missing_docs)]

pub mod backend;
pub mod cluster;
pub mod consensus;
pub mod dimensionality;
pub mod representation;
pub mod rng;
pub mod vectorizers;

mod distribution;
mod hierarchy;
mod linkage;
mod model;
mod outliers;
mod text;
mod traits;
mod types;

#[cfg(test)]
mod test_support;

pub use distribution::DistributionOptions;
pub use hierarchy::HierarchyRow;
pub use model::{BERTopic, DocumentInfo, NrTopics, Params, RepresentationModel, Stages, TopicInfo, UpdateOptions};
pub use outliers::OutlierStrategy;
pub use text::default_tokenize;
pub use traits::{Clusterer, Embedder, Reducer, Representation, TopicContext, TopicWords, Vectorizer, Weighting};
pub use types::{Csr, Error, Matrix, OUTLIER, Prediction, Result, Topic};

/// The README's examples, compiled and run as doctests. They use the default stages.
#[cfg(all(doctest, feature = "umap", feature = "hdbscan"))]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;
