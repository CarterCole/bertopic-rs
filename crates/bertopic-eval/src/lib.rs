//! Evaluation of topic models, as the BERTopic and gensim tools compute them.
//!
//! - [`CoherenceModel`]: topic coherence as gensim's `CoherenceModel` computes it:
//!   `u_mass`, `c_v`, `c_npmi` and `c_uci` ([`Measure`]), over tokenised texts. Parity
//!   with gensim 4.4 is tested on the BERTopic fixtures (`pyref/bertopic-eval.py`).
//! - [`topic_diversity`]: the share of distinct words among the topics' top words, as
//!   OCTIS defines it.
//! - [`normalized_mutual_info`] and [`adjusted_rand_index`]: agreement between two
//!   labelings, with scikit-learn's defaults.
//! - [`tokenize`]: the tokeniser the fixtures use, which is scikit-learn's
//!   `CountVectorizer` default.
//!
//! Topic words and texts are plain word lists, so this crate needs no model and
//! does not depend on the other crates. Errors come from [`bertopic_core::Error`].
//!
//! Parity fixtures live in `fixtures/bertopic-eval/eval.json`, written by
//! `pyref/bertopic-eval.py`. The integration tests in `tests/parity.rs` compare every
//! per-topic and aggregate coherence value with gensim's, and NMI and ARI with
//! scikit-learn's, to 1e-6.

mod agreement;
mod coherence;
mod diversity;
mod tokenize;

pub use agreement::{adjusted_rand_index, normalized_mutual_info};
pub use coherence::{CoherenceModel, Measure};
pub use diversity::topic_diversity;
pub use tokenize::tokenize;
