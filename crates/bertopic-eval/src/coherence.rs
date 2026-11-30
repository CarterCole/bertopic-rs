//! Topic coherence as gensim's `CoherenceModel` computes it.
//!
//! A coherence measure runs four stages (Röder, Both and Hinneburg, 2015): segment
//! each topic's words into pairs or sets, estimate word and co-occurrence counts from
//! the reference texts, confirm each segment with a measure, and average. This follows
//! gensim 4.4's `gensim/models/coherencemodel.py` and `gensim/topic_coherence/`,
//! including how they slide windows, so values agree with gensim's to rounding.
//!
//! How this differs from gensim, and why:
//! - Inputs are word lists, not gensim `Dictionary` ids. The vocabulary is the set of
//!   words in the texts, which is what gensim's `Dictionary(texts)` holds. A topic
//!   word that occurs in no text is dropped from its topic, as gensim drops it.
//! - gensim's sliding-window accumulator has a quirk: when the window moves on, it
//!   clears the word that left even if that word still occurs later in the window.
//!   This module reproduces that, so the counts match gensim's, not an idealised
//!   sliding window's.
//! - gensim cuts topics to `topn` only when its first topic is longer than `topn`,
//!   and then cuts every topic. This module does the same, so mixed-length topics
//!   come out as gensim returns them.
//! - Outputs are `f64` throughout. NaN appears where gensim gives NaN (for example a
//!   one-word topic under `u_mass`, which has no segments to average).

use std::collections::{HashMap, HashSet};

use bertopic_core::{Error, Result};

/// Added to probabilities before taking logarithms, as gensim's `EPSILON`.
const EPSILON: f64 = 1e-12;

/// The coherence measures gensim's `CoherenceModel` offers for tokenised topics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Measure {
    /// `u_mass`: whole-document co-occurrence, with the log conditional probability of
    /// each word given the topic's earlier words (Mimno et al., 2011).
    UMass,
    /// `c_v`: sliding-window co-occurrence, NPMI between each word and the topic's
    /// words, and the cosine between those context vectors.
    CV,
    /// `c_npmi`: sliding-window co-occurrence with normalised pointwise mutual
    /// information between word pairs.
    CNpmi,
    /// `c_uci`: sliding-window co-occurrence with pointwise mutual information between
    /// word pairs.
    CUci,
}

impl Measure {
    /// gensim's name for the measure: `u_mass`, `c_v`, `c_npmi` or `c_uci`.
    pub fn name(self) -> &'static str {
        match self {
            Measure::UMass => "u_mass",
            Measure::CV => "c_v",
            Measure::CNpmi => "c_npmi",
            Measure::CUci => "c_uci",
        }
    }

    /// gensim's default sliding window: 110 for `c_v`, 10 for `c_npmi` and `c_uci`.
    /// `u_mass` counts whole documents, so it has none.
    pub fn default_window_size(self) -> Option<usize> {
        match self {
            Measure::UMass => None,
            Measure::CV => Some(110),
            Measure::CNpmi | Measure::CUci => Some(10),
        }
    }
}

/// gensim's `CoherenceModel` for topics given as word lists.
///
/// `texts` are tokenised documents (see [`crate::tokenize`]). Each topic is a list of
/// words, best first. The model returns each topic's coherence, and their mean is the
/// model's coherence, as gensim's `get_coherence` gives.
///
/// ```
/// use bertopic_eval::{CoherenceModel, Measure, tokenize};
///
/// let docs: Vec<Vec<String>> = ["the cat sat", "the dog ran", "a cat ran"].iter().map(|d| tokenize(d)).collect();
/// let topics = vec![vec!["cat".to_string(), "ran".to_string()]];
/// let per_topic = CoherenceModel::new(Measure::UMass).per_topic(&docs, &topics).unwrap();
/// assert_eq!(per_topic.len(), 1);
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoherenceModel {
    measure: Measure,
    window_size: Option<usize>,
    topn: usize,
}

impl CoherenceModel {
    /// The model gensim builds by default for `measure`: the measure's window size and
    /// `topn` 20.
    pub fn new(measure: Measure) -> CoherenceModel {
        CoherenceModel {
            measure,
            window_size: None,
            topn: 20,
        }
    }

    /// Use `window_size` in place of the measure's default. `u_mass` ignores it, as
    /// gensim does.
    pub fn with_window_size(mut self, window_size: usize) -> CoherenceModel {
        self.window_size = Some(window_size);
        self
    }

    /// Keep at most `topn` words per topic, as gensim's `topn` does.
    pub fn with_topn(mut self, topn: usize) -> CoherenceModel {
        self.topn = topn;
        self
    }

    /// The window this model slides, or `None` for `u_mass`.
    pub fn window_size(&self) -> Option<usize> {
        match self.measure {
            Measure::UMass => None,
            _ => self.window_size.or(self.measure.default_window_size()),
        }
    }

    /// Each topic's coherence, in the order the topics are given.
    ///
    /// Errors when there are no texts or no topics, when `topn` or the window is 0,
    /// and when a topic has no word that occurs in the texts (gensim raises there too).
    pub fn per_topic<S: AsRef<str>>(
        &self,
        texts: &[Vec<S>],
        topics: &[Vec<S>],
    ) -> Result<Vec<f64>> {
        if texts.is_empty() {
            return Err(Error::Param("coherence needs at least one text".into()));
        }
        if self.topn == 0 {
            return Err(Error::Param("topn must be at least 1".into()));
        }
        let window = self.window_size().unwrap_or(0);
        if self.measure != Measure::UMass && window == 0 {
            return Err(Error::Param(
                "the sliding window must be at least 1 word".into(),
            ));
        }

        let texts: Vec<Vec<&str>> = texts
            .iter()
            .map(|d| d.iter().map(AsRef::as_ref).collect())
            .collect();
        let topics: Vec<Vec<&str>> = topics
            .iter()
            .map(|t| t.iter().map(AsRef::as_ref).collect())
            .collect();
        let vocabulary: HashSet<&str> = texts.iter().flatten().copied().collect();
        let topics = known_topics(&vocabulary, &topics, self.topn)?;

        // Each distinct topic word gets an index; counts are kept over these indices.
        let mut index: HashMap<&str, usize> = HashMap::new();
        for w in topics.iter().flatten().copied() {
            let next = index.len();
            index.entry(w).or_insert(next);
        }
        let ids: Vec<Vec<usize>> = topics
            .iter()
            .map(|t| t.iter().map(|w| index[w]).collect())
            .collect();

        let stats = match self.measure {
            Measure::UMass => document_stats(&texts, &index),
            _ => window_stats(&texts, &index, window),
        };
        Ok(ids
            .iter()
            .map(|topic| self.measure.confirm(&stats, topic))
            .collect())
    }

    /// The model's coherence: the mean of [`CoherenceModel::per_topic`] (gensim's
    /// `get_coherence`). Same errors.
    pub fn coherence<S: AsRef<str>>(&self, texts: &[Vec<S>], topics: &[Vec<S>]) -> Result<f64> {
        Ok(mean(&self.per_topic(texts, topics)?))
    }
}

/// Drop topic words absent from the texts, then cut the topics to `topn` as gensim
/// does: only if its first topic is longer than `topn`, and then every topic.
fn known_topics<'a>(
    vocabulary: &HashSet<&str>,
    topics: &[Vec<&'a str>],
    topn: usize,
) -> Result<Vec<Vec<&'a str>>> {
    if topics.is_empty() {
        return Err(Error::Param("coherence needs at least one topic".into()));
    }
    let mut known = Vec::with_capacity(topics.len());
    for (i, topic) in topics.iter().enumerate() {
        let words: Vec<&'a str> = topic
            .iter()
            .copied()
            .filter(|w| vocabulary.contains(w))
            .collect();
        if words.is_empty() {
            return Err(Error::Param(format!(
                "topic {i} has no words that occur in the texts"
            )));
        }
        known.push(words);
    }
    if known[0].len() > topn {
        known.iter_mut().for_each(|t| t.truncate(topn));
    }
    Ok(known)
}

/// Counts over the topic words, as gensim's accumulators keep them.
struct Stats {
    /// Documents (for `u_mass`) or sliding windows (for the others) counted.
    total: f64,
    /// For each word, how many of those contain it.
    occurrences: Vec<f64>,
    /// Row-major `n x n`: how many of those contain both words. The diagonal is
    /// `occurrences`, as gensim's symmetrised matrix has it.
    co: Vec<f64>,
    n: usize,
}

impl Stats {
    fn co(&self, a: usize, b: usize) -> f64 {
        self.co[a * self.n + b]
    }
}

/// Document-level counts for `u_mass`: a word counts in a document if it occurs there.
fn document_stats(texts: &[Vec<&str>], index: &HashMap<&str, usize>) -> Stats {
    let n = index.len();
    let mut occ = vec![0u64; n];
    let mut co = vec![0u64; n * n];
    for doc in texts {
        let mut present: Vec<usize> = doc.iter().filter_map(|w| index.get(w).copied()).collect();
        present.sort_unstable();
        present.dedup();
        for &a in &present {
            occ[a] += 1;
        }
        for (k, &a) in present.iter().enumerate() {
            for &b in &present[k + 1..] {
                co[a * n + b] += 1;
                co[b * n + a] += 1;
            }
        }
    }
    finish(texts.len(), occ, co, n)
}

/// Sliding-window counts for the other measures, following gensim's
/// `WordOccurrenceAccumulator`: each text gives its windows of `window` words (or the
/// whole text when it is shorter, which an empty text also gives), and a word counts
/// in a window if it is in it.
///
/// Words outside the topics are replaced by a placeholder that keeps the window's
/// length, as gensim's "none token" does. gensim updates its per-word flags by
/// clearing the word that leaves the window and setting the word that enters; that is
/// reproduced here exactly, including the quirk that a repeated word is cleared when
/// its first copy leaves.
fn window_stats(texts: &[Vec<&str>], index: &HashMap<&str, usize>, window: usize) -> Stats {
    let n = index.len();
    let none = n;
    let mut flags = vec![false; n + 1];
    let mut occ = vec![0u64; n];
    let mut co = vec![0u64; n * n];
    let mut total = 0usize;
    for doc in texts {
        let ids: Vec<usize> = doc
            .iter()
            .map(|w| index.get(w).copied().unwrap_or(none))
            .collect();
        let len = ids.len();
        let starts = if len >= window {
            0..=len - window
        } else {
            0..=0
        };
        let mut started = false;
        let mut edge = 0;
        for s in starts {
            total += 1;
            let end = if len >= window { s + window } else { len };
            let win = &ids[s..end];
            if win.is_empty() {
                continue;
            }
            if started {
                flags[edge] = false;
                flags[win[win.len() - 1]] = true;
            } else {
                flags.fill(false);
                for &u in win {
                    flags[u] = true;
                }
                started = true;
            }
            edge = win[0];
            let present: Vec<usize> = (0..n).filter(|&i| flags[i]).collect();
            for &a in &present {
                occ[a] += 1;
            }
            for (k, &a) in present.iter().enumerate() {
                for &b in &present[k + 1..] {
                    co[a * n + b] += 1;
                    co[b * n + a] += 1;
                }
            }
        }
    }
    finish(total, occ, co, n)
}

/// Set the diagonal to the occurrence counts and convert to `f64`.
fn finish(total: usize, occ: Vec<u64>, mut co: Vec<u64>, n: usize) -> Stats {
    for (i, &c) in occ.iter().enumerate() {
        co[i * n + i] = c;
    }
    Stats {
        total: total as f64,
        occurrences: occ.iter().map(|&c| c as f64).collect(),
        co: co.iter().map(|&c| c as f64).collect(),
        n,
    }
}

impl Measure {
    /// One topic's coherence (its words as indices into `stats`): segment, confirm and
    /// aggregate, as gensim's pipeline for this measure does.
    fn confirm(self, stats: &Stats, topic: &[usize]) -> f64 {
        match self {
            Measure::UMass => {
                // s_one_pre: each word after the first, paired with each word before it.
                let mut sims = Vec::new();
                for j in 1..topic.len() {
                    for &i in &topic[..j] {
                        sims.push(log_conditional(stats, topic[j], i));
                    }
                }
                mean(&sims)
            }
            Measure::CUci | Measure::CNpmi => {
                // s_one_one: every ordered pair of distinct positions.
                let mut sims = Vec::new();
                for (i, &a) in topic.iter().enumerate() {
                    for (j, &b) in topic.iter().enumerate() {
                        if i != j {
                            sims.push(if self == Measure::CUci {
                                pmi(stats, a, b)
                            } else {
                                npmi(stats, a, b)
                            });
                        }
                    }
                }
                mean(&sims)
            }
            Measure::CV => context_cosines(stats, topic),
        }
    }
}

/// gensim's `log_conditional_probability` for one pair (`prime`, `star`). A word that
/// occurs nowhere scores 0, as gensim's caught division by zero does.
fn log_conditional(stats: &Stats, prime: usize, star: usize) -> f64 {
    let star_count = stats.occurrences[star];
    if star_count == 0.0 {
        return 0.0;
    }
    (((stats.co(prime, star) / stats.total) + EPSILON) / (star_count / stats.total)).ln()
}

/// gensim's `log_ratio_measure` (not normalised): the pointwise mutual information of
/// two words.
fn pmi(stats: &Stats, a: usize, b: usize) -> f64 {
    let n = stats.total;
    let numerator = (stats.co(a, b) / n) + EPSILON;
    let denominator = (stats.occurrences[a] / n) * (stats.occurrences[b] / n);
    (numerator / denominator).ln()
}

/// gensim's `log_ratio_measure` with `normalize=True`: PMI divided by `-log` of the
/// co-occurrence probability.
fn npmi(stats: &Stats, a: usize, b: usize) -> f64 {
    let p = stats.co(a, b) / stats.total;
    pmi(stats, a, b) / -(p + EPSILON).ln()
}

/// gensim's `c_v` confirmation: for each word in the topic, the cosine between its
/// NPMI context vector and the topic's context vector. A context vector holds, for each
/// topic word, the NPMI between it and the words it is compared with, summed over
/// occurrences as gensim adds them. Repeated topic words count once per occurrence.
fn context_cosines(stats: &Stats, topic: &[usize]) -> f64 {
    // The distinct words, in order of first appearance, and each occurrence's slot.
    let mut local = vec![usize::MAX; stats.n];
    let mut slots: Vec<usize> = Vec::new();
    let mut pos = Vec::with_capacity(topic.len());
    for &w in topic {
        if local[w] == usize::MAX {
            local[w] = slots.len();
            slots.push(w);
        }
        pos.push(local[w]);
    }
    let k = slots.len();
    let mut sim = vec![0.0; k * k];
    for (a, &wa) in slots.iter().enumerate() {
        for (b, &wb) in slots.iter().enumerate() {
            sim[a * k + b] = npmi(stats, wa, wb);
        }
    }

    // The whole topic's context vector: each occurrence adds its NPMI with every word.
    let mut topic_vec = vec![0.0; k];
    for &uj in &pos {
        for &ui in &pos {
            topic_vec[uj] += sim[ui * k + uj];
        }
    }
    let topic_norm = magnitude(&topic_vec);

    let mut cosines = Vec::with_capacity(pos.len());
    for &ui in &pos {
        let mut vec = vec![0.0; k];
        for &uj in &pos {
            vec[uj] += sim[ui * k + uj];
        }
        let dot: f64 = vec.iter().zip(&topic_vec).map(|(a, b)| a * b).sum();
        cosines.push(dot / (magnitude(&vec) * topic_norm));
    }
    mean(&cosines)
}

fn magnitude(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// The arithmetic mean; NaN for an empty slice, as numpy's `mean` gives.
fn mean(xs: &[f64]) -> f64 {
    xs.iter().sum::<f64>() / xs.len() as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    fn docs(v: &[&str]) -> Vec<Vec<String>> {
        v.iter().map(|d| crate::tokenize(d)).collect()
    }

    fn refs(v: &[Vec<String>]) -> Vec<Vec<&str>> {
        v.iter()
            .map(|d| d.iter().map(String::as_str).collect())
            .collect()
    }

    fn topic(words: &[&str]) -> Vec<String> {
        words.iter().map(|w| w.to_string()).collect()
    }

    #[test]
    fn u_mass_counts_documents() {
        // "cat" is in 2 of 3 docs and "ran" in 2; both are in the third.
        let texts = docs(&["the cat sat", "the dog ran", "a cat ran"]);
        let index: HashMap<&str, usize> = [("cat", 0), ("ran", 1)].into_iter().collect();
        let stats = document_stats(&refs(&texts), &index);
        assert_eq!(stats.total, 3.0);
        assert_eq!(stats.occurrences, [2.0, 2.0]);
        assert_eq!(stats.co(0, 1), 1.0);
        assert_eq!(stats.co(1, 1), 2.0);
        let want = (((1.0 / 3.0) + EPSILON) / (2.0 / 3.0)).ln();
        assert!((log_conditional(&stats, 0, 1) - want).abs() < 1e-12);
    }

    #[test]
    fn sliding_window_clears_a_repeated_word_as_gensim_does() {
        // Window 3 over "red apple red fruit": windows [red apple red] and
        // [apple red fruit]. Sliding clears "red" (the first copy leaves) even though
        // a copy is still in the window, so "red" is not counted in the second window.
        let texts = docs(&["red apple red fruit"]);
        let index: HashMap<&str, usize> = [("red", 0), ("apple", 1), ("fruit", 2)]
            .into_iter()
            .collect();
        let stats = window_stats(&refs(&texts), &index, 3);
        assert_eq!(stats.total, 2.0);
        assert_eq!(stats.occurrences, [1.0, 2.0, 1.0]);
        assert_eq!(stats.co(0, 1), 1.0);
        assert_eq!(stats.co(1, 2), 1.0);
        assert_eq!(stats.co(0, 2), 0.0);
    }

    #[test]
    fn short_and_empty_texts_are_one_window_each() {
        let texts = docs(&["dog", "", "dog ball"]);
        let index: HashMap<&str, usize> = [("dog", 0), ("ball", 1)].into_iter().collect();
        let stats = window_stats(&refs(&texts), &index, 5);
        assert_eq!(stats.total, 3.0);
        assert_eq!(stats.occurrences, [2.0, 1.0]);
    }

    #[test]
    fn segmentation_orders_match_gensim() {
        // s_one_pre pairs each later word with earlier ones; s_one_one uses all ordered pairs.
        let texts = docs(&["ant bee cow"]);
        let index: HashMap<&str, usize> =
            [("ant", 0), ("bee", 1), ("cow", 2)].into_iter().collect();
        let stats = window_stats(&refs(&texts), &index, 3);
        assert!((pmi(&stats, 0, 1) - pmi(&stats, 1, 0)).abs() < 1e-15);
        // A one-word topic has no segments under u_mass or c_uci, so its mean is NaN.
        assert!(Measure::UMass.confirm(&stats, &[0]).is_nan());
        assert!(Measure::CUci.confirm(&stats, &[0]).is_nan());
    }

    #[test]
    fn missing_topic_words_are_dropped_and_all_missing_errors() {
        let texts = docs(&["red apple fruit", "dog ball"]);
        let model = CoherenceModel::new(Measure::UMass);
        let got = model.per_topic(
            &texts,
            &[topic(&["red", "zebra", "apple"]), topic(&["dog", "ball"])],
        );
        assert_eq!(got.unwrap().len(), 2);
        let err = model.per_topic(&texts, &[topic(&["zebra"])]).unwrap_err();
        assert!(err.to_string().contains("topic 0 has no words"));
    }

    #[test]
    fn truncation_follows_the_first_topic() {
        let texts = docs(&["ant bee cow dog eel"]);
        let long = topic(&["ant", "bee", "cow", "dog"]);
        // The first topic has 2 words, not more than topn 3, so no topic is cut: the
        // second keeps all 4 words, as it does with topn 4.
        let mixed = [topic(&["ant", "bee"]), long.clone()];
        let uncut = CoherenceModel::new(Measure::CUci)
            .with_topn(3)
            .per_topic(&texts, &mixed)
            .unwrap();
        let full = CoherenceModel::new(Measure::CUci)
            .with_topn(4)
            .per_topic(&texts, &mixed)
            .unwrap();
        assert_eq!(uncut, full);
        // With the long topic first it is cut to 3 words.
        let cut = CoherenceModel::new(Measure::CUci)
            .with_topn(3)
            .per_topic(&texts, std::slice::from_ref(&long))
            .unwrap();
        let three = CoherenceModel::new(Measure::CUci)
            .with_topn(3)
            .per_topic(&texts, &[topic(&["ant", "bee", "cow"])])
            .unwrap();
        assert_eq!(cut, three);
    }

    #[test]
    fn rejects_bad_parameters() {
        let texts = docs(&["ant bee"]);
        assert!(
            CoherenceModel::new(Measure::CV)
                .with_window_size(0)
                .per_topic(&texts, &[topic(&["ant"])])
                .is_err()
        );
        assert!(
            CoherenceModel::new(Measure::CUci)
                .with_topn(0)
                .per_topic(&texts, &[topic(&["ant"])])
                .is_err()
        );
        assert!(
            CoherenceModel::new(Measure::UMass)
                .per_topic::<String>(&[], &[topic(&["a"])])
                .is_err()
        );
        assert!(
            CoherenceModel::new(Measure::UMass)
                .per_topic::<String>(&texts, &[])
                .is_err()
        );
    }
}
