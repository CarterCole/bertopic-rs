//! BERTopic in Rust: embed documents, reduce, cluster, and describe each cluster
//! with class-based TF-IDF over its words, giving bag-of-words topics grouped by
//! meaning.
//!
//! `BERTopic` holds one boxed stage per step (`bertopic_core` traits) and offers
//! BERTopic's API: `fit_transform` (with optional precomputed embeddings),
//! `transform`, `get_topic`, `get_topic_info`, `get_document_info`,
//! `approximate_distribution`, `find_topics`, `reduce_topics`, `reduce_outliers`,
//! and `update_topics`.
