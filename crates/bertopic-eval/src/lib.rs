//! Evaluation of topic models.
//!
//! - Coherence as gensim's CoherenceModel computes it: `c_npmi`, `c_v`, `u_mass`,
//!   `c_uci`, over a tokenised reference corpus.
//! - Topic diversity (share of unique words among the topics' top words).
//! - Agreement with reference labels: NMI and adjusted Rand index.
