//! Representation models that refine topic words, implementing
//! `bertopic_core::Representation`.
//!
//! - [`KeyBertInspired`]: candidate words from c-TF-IDF, scored by cosine similarity
//!   between their embeddings and the topic's representative documents.
//! - [`MaximalMarginalRelevance`]: re-rank words for relevance and diversity.
//! - [`Chain`]: representation models applied in order.
//!
//! Representative documents come from [`representative_docs`], which reproduces
//! BERTopic's sampling with NumPy's generator (see [`rng`]). It needs only what
//! `TopicContext` carries: it rebuilds the per-document c-TF-IDF weights from the
//! documents and checks them against the context's c-TF-IDF matrix.
//!
//! # Parity with BERTopic 0.17.4
//!
//! Checked against the Python outputs in `fixtures/bertopic-represent/` (written by
//! `pyref/bertopic-represent.py`) and `fixtures/shared/pipeline.json`.
//!
//! - KeyBERTInspired, default parameters, given BERTopic's candidate words: the words
//!   match `pipeline.json` for all 7 topics, in order, with scores within 3e-7.
//! - KeyBERTInspired with other parameters (`top_n_words` 5, `nr_repr_docs` 3,
//!   `nr_samples` 50, `nr_candidate_words` 40) and with precomputed embeddings, which
//!   reproduces BERTopic's positional indexing of them: words and scores match.
//! - Representative documents: the unique draws and the chosen documents match BERTopic's
//!   for the default and the second parameter set.
//! - MaximalMarginalRelevance: `mmr()` matches BERTopic's for diversities 0, 0.1, 0.3, 0.7
//!   and 1. The class matches BERTopic's output for 0.1 and 0.3 when both use the same
//!   joined-words embedding (see below).
//!
//! # Differences from BERTopic, and why
//!
//! - Ties at the candidate cut. BERTopic takes the top `nr_candidate_words` with NumPy's
//!   `argpartition`, whose choice among words tied at the cut depends on NumPy's
//!   internal order and on how SciPy stored the matrix. [`KeyBertInspired::candidate_words`]
//!   breaks ties by column instead. On `pipeline.json` that changes the candidates of
//!   topics -1, 0 and 1, and so their top words; the other four topics are unchanged.
//!   Pass BERTopic's candidates to [`KeyBertInspired::extract_with_candidates`] to
//!   reproduce it exactly.
//! - The empty word. BERTopic pads a topic's candidate words with empty strings when it has
//!   fewer non-zero terms than `nr_candidate_words`, and embeds them. Their embedding is
//!   not in the fixtures, so the tests embed them as zeros, which gives them similarity 0.
//!   `pipeline.json` has no empty word among any topic's top words, and zeros reproduce
//!   that. Whether the real embedding would also stay out is not checked here.
//! - The joined-words embedding. MaximalMarginalRelevance embeds each topic's words joined
//!   by spaces. That embedding is not in `fixtures/shared/`, so the parity tests use a
//!   stand-in: the mean of the words' embeddings. Full parity needs the real embedding of
//!   each topic's joined words, written by the model run that produced
//!   `fixtures/shared/`.
//! - Representative document order. BERTopic returns them in `argpartition` order; here
//!   they are most similar first. The embeddings they average are the same, so
//!   KeyBERTInspired's output does not depend on the order.
//! - `TopicContext` lacks the per-document weights, so [`representative_docs`] rebuilds
//!   them, and errors if the context's c-TF-IDF is not the default weighting.

pub mod chain;
pub mod docs;
pub mod keybert;
pub mod mmr;
pub mod rng;

pub use chain::Chain;
pub use docs::{RepresentativeDocs, representative_docs};
pub use keybert::KeyBertInspired;
pub use mmr::{MaximalMarginalRelevance, mmr};
