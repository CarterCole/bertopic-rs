//! Document embedders on candle, implementing `bertopic_core::Embedder`.
//!
//! - Sentence-transformers BERT models (all-MiniLM-L6-v2, BERTopic's default): mean
//!   pooling over the attention mask, then L2 normalisation, matching
//!   sentence-transformers' output.
//! - Any precomputed embeddings (a fixed matrix, for tests and for callers who embed
//!   elsewhere).
