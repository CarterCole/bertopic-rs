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
//!   and 1. The class reproduces `pipeline.json`'s MMR words, in order, with scores within
//!   1e-5, when given BERTopic's base 30 words per topic.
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
//! - Ties at the cut, for the candidates (top 100) and for MMR's base (top 30). BERTopic
//!   breaks ties with NumPy's `argpartition`, whose choice depends on NumPy's internal order
//!   and on how SciPy stored the matrix. [`KeyBertInspired::candidate_words`] breaks ties by
//!   weight, then by ascending vocabulary index. Under that rule, on `pipeline.json`:
//!   - the candidates differ for topics -1, 0 and 1, so KeyBERT's top words change for those
//!     three (topics 2, 3, 4 and 5 are unchanged);
//!   - the top-30 base differs for topics 0, 2, 3, 4 and 5, so MMR's input differs there.
//!     Each difference swaps words of exactly equal c-TF-IDF score.
//!   Pass BERTopic's candidates to [`KeyBertInspired::extract_with_candidates`] to reproduce
//!   KeyBERT exactly. MMR on the differing bases needs embeddings of their joined words,
//!   which the fixtures do not hold, so those topics are not checked end to end.
//! - The empty word and the joined words are embedded from
//!   `fixtures/shared/embedded_strings.json`, the embeddings BERTopic returned during the
//!   shared fit. The tests fail on any other string.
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
