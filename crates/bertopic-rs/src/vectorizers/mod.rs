//! Counting and weighting words per topic: BERTopic's `bertopic.vectorizers` and the
//! scikit-learn `CountVectorizer` it uses.
//!
//! - [`CountVectorizer`] is scikit-learn's `CountVectorizer` as BERTopic uses it:
//!   lowercasing, the token pattern `(?u)\b\w\w+\b` with Python's Unicode `\w`,
//!   `ngram_range`, stop words (including scikit-learn's English list), `min_df`,
//!   `max_df`, `max_features`, and the vocabulary sorted by code point. It implements
//!   [`crate::Vectorizer`].
//! - [`ClassTfidf`] is BERTopic's `ClassTfidfTransformer`: `bm25_weighting`,
//!   `reduce_frequent_words`, and seed words through a per-term idf multiplier. It
//!   implements [`crate::Weighting`].
//!
//! # Differences from scikit-learn and BERTopic
//!
//! - **Ties at the `max_features` cut.** scikit-learn keeps the most frequent terms
//!   with `numpy.argsort`, which is not stable, so which of several terms tied at the
//!   cut it keeps is not defined by the algorithm. This crate keeps the earliest in
//!   sorted order. Where the cut has no tie the selection is identical. The parity
//!   tests check that both selections are valid top-k lists and that they differ only
//!   among terms tied at the cut.
//! - **Options not ported.** `strip_accents`, custom `analyzer`, `tokenizer` and
//!   `preprocessor`, `binary`, `vocabulary` (a fixed list), and `dtype` are not
//!   implemented, because BERTopic's default pipeline does not use them. `input` is
//!   always a list of strings.
//! - **Text preprocessing belongs to the caller.** BERTopic's `_preprocess_text`
//!   (which removes punctuation when `language="english"` and no embedding model is
//!   given) is not here; `bertopic` applies it before counting.
//! - **Unicode versions.** Word characters are generated from Python 3.12's tables
//!   (Unicode 15.0). Lowercasing uses Rust's tables, which are newer, so characters
//!   assigned after Unicode 15.0 may differ.
//!
//! # Parity
//!
//! `tests/countvectorizer_parity.rs` checks vocabularies and counts against
//! scikit-learn 1.9.1 on the meanings documents, the topics joined per topic, and a
//! set of awkward Unicode strings. `tests/ctfidf_parity.rs` checks `counts_per_topic`
//! and `c_tf_idf` from `fixtures/shared/pipeline.json` to 1e-9 relative, and the
//! variants against `fixtures/bertopic-ctfidf/ctfidf.json`, which BERTopic 0.17.4
//! produced with its own `_c_tf_idf`.

mod count;
mod ctfidf;
mod tables;

pub use count::{Bound, CountVectorizer, StopWords};
pub use ctfidf::{ClassTfidf, SEED_TOPIC_MULTIPLIER, seed_multiplier};
pub use tables::ENGLISH_STOP_WORDS;
