//! The crate's error type.

use std::fmt;

/// Why a score could not be computed.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// The corpus has no texts.
    EmptyCorpus,
    /// No topics were given.
    NoTopics,
    /// A topic has no word that occurs in the texts. gensim raises here too.
    UnknownTopic {
        /// The topic's position in the list, from 0.
        topic: usize,
    },
    /// A topic has fewer words than topic diversity's `topk`.
    TopicTooShort {
        /// The topic's position in the list, from 0.
        topic: usize,
        /// How many words it has.
        len: usize,
        /// How many words were asked for.
        topk: usize,
    },
    /// A size parameter (`topn`, `window_size` or `topk`, named here) is 0. Each must
    /// be at least 1.
    ZeroParameter(&'static str),
    /// The two labelings have different lengths.
    LengthMismatch {
        /// The number of true labels.
        true_len: usize,
        /// The number of predicted labels.
        pred_len: usize,
    },
    /// The labelings are empty.
    NoLabels,
    /// A measure name that is not `u_mass`, `c_v`, `c_npmi` or `c_uci`.
    UnknownMeasure(String),
}

/// A `Result` with this crate's [`Error`].
pub type Result<T> = std::result::Result<T, Error>;

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::EmptyCorpus => f.write_str("the corpus has no texts"),
            Error::NoTopics => f.write_str("no topics were given"),
            Error::UnknownTopic { topic } => {
                write!(f, "topic {topic} has no word that occurs in the texts")
            }
            Error::TopicTooShort { topic, len, topk } => {
                write!(f, "topic {topic} has {len} words, fewer than topk {topk}")
            }
            Error::ZeroParameter(name) => write!(f, "{name} must be at least 1"),
            Error::LengthMismatch { true_len, pred_len } => {
                write!(f, "{true_len} true labels but {pred_len} predicted")
            }
            Error::NoLabels => f.write_str("the labelings are empty"),
            Error::UnknownMeasure(name) => write!(
                f,
                "unknown coherence measure {name:?}; expected u_mass, c_v, c_npmi or c_uci"
            ),
        }
    }
}

impl std::error::Error for Error {}
