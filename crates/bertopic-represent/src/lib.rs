//! Representation models that refine topic words, implementing
//! `bertopic_core::Representation`.
//!
//! - KeyBERTInspired: candidate words from c-TF-IDF, scored by cosine between their
//!   embeddings and the topic's representative documents.
//! - MaximalMarginalRelevance: re-rank words for relevance and diversity.
//! - Chains of representation models, applied in order.
