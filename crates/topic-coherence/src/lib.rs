//! Topic coherence for any topic model, with the numbers gensim gives.
//!
//! Topics are plain word lists, best word first, so they can come from LDA, NMF,
//! BERTopic, hLDA or anything else. The crate scores them as the Python tools do:
//!
//! - [`CoherenceModel`]: topic coherence as gensim 4.4's `CoherenceModel` computes it,
//!   with the measures `u_mass`, `c_v`, `c_npmi` and `c_uci` ([`Measure`]), counted in
//!   reference texts held by a [`Corpus`].
//! - [`topic_diversity`]: the share of distinct words among the topics' top words, as
//!   OCTIS defines it.
//! - [`normalized_mutual_info`] and [`adjusted_rand_index`]: agreement between two
//!   labelings of the same documents, with scikit-learn's defaults.
//! - [`tokenize`]: scikit-learn's default `CountVectorizer` tokeniser, for texts that
//!   were tokenised that way (BERTopic's default).
//!
//! ```
//! use topic_coherence::{CoherenceModel, Corpus, Measure, tokenize};
//!
//! let docs = [
//!     "The cat chased the mouse around the house",
//!     "A dog and a cat slept in the house",
//!     "Stock prices fell as the market opened",
//!     "The market rallied and stock prices rose",
//! ];
//! // Tokenise the texts as the topic model did, and build the corpus once.
//! let corpus: Corpus = docs.iter().map(|d| tokenize(d)).collect();
//! let topics = [["cat", "house", "dog"], ["stock", "market", "prices"]];
//!
//! for measure in Measure::ALL {
//!     let coherence = CoherenceModel::new(&corpus, measure).score(&topics)?;
//!     assert_eq!(coherence.per_topic.len(), 2);
//!     println!("{measure}: {:.3}", coherence.mean);
//! }
//! # Ok::<(), topic_coherence::Error>(())
//! ```
//!
//! # The measures
//!
//! A coherence measure runs four stages (Röder, Both and Hinneburg, 2015): segment each
//! topic's words into pairs or sets, estimate word and co-occurrence probabilities from
//! the reference texts, confirm each segment with a measure, and average.
//!
//! | [`Measure`] | Counts in | Segments | Confirmation | Default window |
//! |---|---|---|---|---|
//! | [`UMass`](Measure::UMass) (`u_mass`) | whole documents | each word with each earlier word | log conditional probability | none |
//! | [`CV`](Measure::CV) (`c_v`) | sliding windows | each word with the whole topic | cosine of NPMI context vectors | 110 |
//! | [`CNpmi`](Measure::CNpmi) (`c_npmi`) | sliding windows | every ordered pair | normalised PMI | 10 |
//! | [`CUci`](Measure::CUci) (`c_uci`) | sliding windows | every ordered pair | PMI | 10 |
//!
//! A topic's coherence is the mean over its segments, and the topic set's is the mean
//! over its topics. `topn` defaults to 20, as in gensim. Probabilities get gensim's
//! `EPSILON` (1e-12) before each logarithm, so pairs that never co-occur give large
//! negative values rather than infinities, as they do in gensim.
//!
//! # gensim's behaviour, reproduced
//!
//! The aim is gensim's numbers, so where gensim does something unusual this crate does
//! the same:
//!
//! - **Vocabulary.** The vocabulary is every word in the texts, as gensim's
//!   `Dictionary(texts)` holds. A topic word that occurs in no text is dropped from its
//!   topic; a topic left with no word is an error ([`Error::UnknownTopic`]), where
//!   gensim raises.
//! - **Sliding windows.** gensim keeps a flag per word and moves the window by clearing
//!   the flag of the word that leaves and setting the flag of the word that enters. A
//!   repeated word is therefore cleared when its first copy leaves, even if another copy
//!   is still in the window. The counts here match gensim's, not an idealised sliding
//!   window's; the difference is large on short texts with repeats.
//! - **Short texts.** A text no longer than the window, an empty text included, is one
//!   window and counts once in the number of windows.
//! - **`topn`.** gensim cuts topics to `topn` words only when its *first* topic (after
//!   unknown words are dropped) is longer than `topn`, and then cuts every topic. Mixed
//!   lengths come out as gensim returns them.
//! - **`u_mass` and the window.** `u_mass` counts whole documents and ignores any
//!   window size, as gensim does.
//! - **NaN.** A topic with no segments, such as a one-word topic under `u_mass`, `c_uci`
//!   or `c_npmi`, scores NaN, and so does the mean over a topic set that contains one,
//!   as numpy's mean gives. A word with no occurrences scores 0 under `u_mass`, as
//!   gensim's caught division by zero does.
//!
//! Outputs are `f64` throughout.
//!
//! # Parity
//!
//! The repository's parity tests compare every per-topic and aggregate value with
//! gensim 4.4.0, and NMI and ARI with scikit-learn 1.9.1, on a 240-document corpus with
//! three topic sets (all four measures with gensim's default windows) and on a small
//! corpus written to reach the cases above (repeats in windows, empty and short texts,
//! unknown words, explicit windows, `topn` cuts). The largest difference is 2.1e-14.
//! The fixtures and the script that writes them (`pyref/topic-coherence.py`) are in the
//! repository, not the published crate.
//!
//! # Not included
//!
//! gensim's `c_w2v` (word-vector similarity), topics given as dictionary ids or as a
//! gensim model, a bag-of-words corpus in place of texts (gensim builds that from the
//! texts for `u_mass` anyway), and multi-process accumulation.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod agreement;
mod coherence;
mod corpus;
mod diversity;
mod error;
mod tokenize;

pub use agreement::{adjusted_rand_index, normalized_mutual_info};
pub use coherence::{Coherence, CoherenceModel, Measure};
pub use corpus::Corpus;
pub use diversity::topic_diversity;
pub use error::{Error, Result};
pub use tokenize::tokenize;

/// The README's example, compiled and run as a doctest.
#[doc = include_str!("../README.md")]
#[cfg(doctest)]
pub struct ReadmeDoctests;
