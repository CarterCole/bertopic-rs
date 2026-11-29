//! Counting and weighting words per topic.
//!
//! - `CountVectorizer`: scikit-learn's CountVectorizer as BERTopic uses it (lowercase,
//!   token pattern `(?u)\b\w\w+\b`, `ngram_range`, English stop words, `min_df`,
//!   `max_df`, `max_features`, vocabulary in sorted order). Implements
//!   `bertopic_core::Vectorizer`.
//! - `ClassTfidf`: BERTopic's ClassTfidfTransformer (`bm25_weighting`,
//!   `reduce_frequent_words`, seed words with a multiplier). Implements
//!   `bertopic_core::Weighting`.
