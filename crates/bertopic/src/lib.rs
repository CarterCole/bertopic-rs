//! BERTopic in Rust: embed documents, reduce, cluster, and describe each cluster with
//! class-based TF-IDF over its words, giving bag-of-words topics grouped by meaning.
//!
//! [`BERTopic`] holds one boxed stage per step (the traits in `bertopic_core`) and
//! offers BERTopic's API: [`BERTopic::fit_transform`] (with optional precomputed
//! embeddings), [`BERTopic::transform`], [`BERTopic::get_topic`],
//! [`BERTopic::get_topic_info`], [`BERTopic::get_document_info`],
//! [`BERTopic::approximate_distribution`], [`BERTopic::find_topics`],
//! [`BERTopic::reduce_topics`], [`BERTopic::reduce_outliers`] and
//! [`BERTopic::update_topics`].
//!
//! The steps follow `bertopic/_bertopic.py` (BERTopic 0.17.4).
//!
//! # Parity
//!
//! Checked against `fixtures/shared/pipeline.json` and `fixtures/bertopic/methods.json`
//! (Python fits on the 240 shared sentences, with the test doubles standing in for the
//! stage crates): the topic of every document, the probabilities, `topic_info` (counts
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
//!   each document's membership in every topic, which `bertopic_core::Clusterer` does
//!   not provide. They return an error.
//! - `seed_topic_list`, zero-shot topics, guided and hierarchical topics,
//!   `topics_over_time`, `topics_per_class`, `merge_topics`, `delete_topics`, online
//!   `partial_fit`, persistence, and visualisation.
//! - `nr_topics = Auto` needs a reduction clusterer (HDBSCAN with `min_cluster_size = 2`)
//!   set in [`Stages`].
//! - `min_topic_size` is stored in [`Params`] for the caller's clusterer; it does not
//!   build one.

#![warn(missing_docs)]

mod distribution;
mod hierarchy;
mod linkage;
mod model;
mod outliers;
mod rng;
mod text;

pub use bertopic_core::{Clusterer, Embedder, Reducer, Representation, TopicWords, Vectorizer, Weighting};
pub use distribution::DistributionOptions;
pub use hierarchy::HierarchyRow;
pub use model::{BERTopic, DocumentInfo, NrTopics, Params, RepresentationModel, Stages, TopicInfo, UpdateOptions};
pub use outliers::OutlierStrategy;
pub use text::default_tokenize;
