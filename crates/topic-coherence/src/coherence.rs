//! Topic coherence as gensim's `CoherenceModel` computes it.
//!
//! A coherence measure runs four stages (Röder, Both and Hinneburg, 2015): segment
//! each topic's words into pairs or sets, estimate word and co-occurrence counts from
//! the reference texts, confirm each segment with a measure, and average. This follows
//! gensim 4.4's `gensim/models/coherencemodel.py` and `gensim/topic_coherence/`,
//! including how they slide windows, so values agree with gensim's to rounding. The
//! crate docs list where gensim's behaviour is unusual and reproduced here.

use std::fmt;
use std::str::FromStr;

use crate::corpus::Corpus;
use crate::error::{Error, Result};

/// Added to probabilities before taking logarithms, as gensim's `EPSILON`.
const EPSILON: f64 = 1e-12;

/// Marks a corpus word that is in no topic (gensim's "none token").
const NONE: u32 = u32::MAX;

/// The coherence measures gensim's `CoherenceModel` offers for tokenised topics.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Measure {
    /// `u_mass`: whole-document co-occurrence, with the log conditional probability of
    /// each word given each of the topic's earlier words (Mimno et al., 2011).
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
    /// Every measure, in the order gensim's documentation lists them.
    pub const ALL: [Measure; 4] = [Measure::UMass, Measure::CV, Measure::CUci, Measure::CNpmi];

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

impl fmt::Display for Measure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl FromStr for Measure {
    type Err = Error;

    /// Parse gensim's name for a measure, such as `"c_npmi"`.
    fn from_str(s: &str) -> Result<Measure> {
        Measure::ALL
            .into_iter()
            .find(|m| m.name() == s)
            .ok_or_else(|| Error::UnknownMeasure(s.to_owned()))
    }
}

/// A topic set's coherence: each topic's, and their mean.
#[derive(Clone, Debug, PartialEq)]
pub struct Coherence {
    /// Each topic's coherence, in the order the topics were given (gensim's
    /// `get_coherence_per_topic`). NaN where gensim gives NaN, such as a one-word
    /// topic under `u_mass`, which has no word pairs to average.
    pub per_topic: Vec<f64>,
    /// The arithmetic mean of `per_topic` (gensim's `get_coherence`). NaN if any topic
    /// is NaN, as numpy's mean gives.
    pub mean: f64,
}

/// gensim's `CoherenceModel` over a [`Corpus`], for topics given as word lists.
///
/// The model holds the measure and its two parameters, gensim's defaults unless set:
/// `topn` 20, and the measure's [default window](Measure::default_window_size).
/// [`score`](CoherenceModel::score) takes a topic set, so one model can score the
/// topics of several runs, and one corpus can serve several models.
///
/// ```
/// use topic_coherence::{CoherenceModel, Corpus, Measure, tokenize};
///
/// let corpus: Corpus = ["the cat sat", "the dog ran", "a cat ran"].iter().map(|d| tokenize(d)).collect();
/// let model = CoherenceModel::new(&corpus, Measure::UMass);
/// let coherence = model.score([["cat", "ran"]]).unwrap();
/// assert_eq!(coherence.per_topic.len(), 1);
/// // "cat" is in 2 of the 3 texts, and in 1 of them with "ran": log((1/3 + 1e-12) / (2/3)).
/// assert!((coherence.mean - 0.5f64.ln()).abs() < 1e-9);
/// ```
#[derive(Clone, Copy, Debug)]
pub struct CoherenceModel<'a> {
    corpus: &'a Corpus,
    measure: Measure,
    window_size: Option<usize>,
    topn: usize,
}

impl<'a> CoherenceModel<'a> {
    /// gensim's default `topn`: how many of each topic's words are scored.
    pub const DEFAULT_TOPN: usize = 20;

    /// The model gensim builds by default for `measure` over `corpus`: the measure's
    /// window size and `topn` 20.
    pub fn new(corpus: &'a Corpus, measure: Measure) -> CoherenceModel<'a> {
        CoherenceModel {
            corpus,
            measure,
            window_size: None,
            topn: Self::DEFAULT_TOPN,
        }
    }

    /// Slide a window of `window_size` words in place of the measure's default.
    /// `u_mass` ignores it, as gensim does.
    pub fn with_window_size(mut self, window_size: usize) -> CoherenceModel<'a> {
        self.window_size = Some(window_size);
        self
    }

    /// Score at most `topn` words of each topic, cut as gensim cuts them: only when
    /// the first topic (after dropping words not in the corpus) is longer than `topn`,
    /// and then every topic.
    pub fn with_topn(mut self, topn: usize) -> CoherenceModel<'a> {
        self.topn = topn;
        self
    }

    /// The corpus this model counts in.
    pub fn corpus(&self) -> &'a Corpus {
        self.corpus
    }

    /// The measure this model computes.
    pub fn measure(&self) -> Measure {
        self.measure
    }

    /// How many words of each topic are scored.
    pub fn topn(&self) -> usize {
        self.topn
    }

    /// The window this model slides, or `None` for `u_mass`.
    pub fn window_size(&self) -> Option<usize> {
        match self.measure {
            Measure::UMass => None,
            _ => self.window_size.or(self.measure.default_window_size()),
        }
    }

    /// Each topic's coherence and their mean. Topics are word lists, best word first,
    /// such as `&[Vec<String>]`, `[["a", "b"]]` or an iterator of word iterators.
    ///
    /// Words that occur in no text are dropped from their topic, as gensim drops them.
    /// Errors when the corpus has no texts, when there are no topics, when `topn` or
    /// the window is 0, and when a topic has no word that occurs in the texts (gensim
    /// raises there too).
    pub fn score<I, T, W>(&self, topics: I) -> Result<Coherence>
    where
        I: IntoIterator<Item = T>,
        T: IntoIterator<Item = W>,
        W: AsRef<str>,
    {
        if self.corpus.is_empty() {
            return Err(Error::EmptyCorpus);
        }
        if self.topn == 0 {
            return Err(Error::ZeroParameter("topn"));
        }
        let window = self.window_size();
        if window == Some(0) {
            return Err(Error::ZeroParameter("window_size"));
        }
        let topics = known_topics(self.corpus, topics, self.topn)?;
        let words = TopicWords::new(self.corpus, &topics);
        let stats = accumulate(self.corpus, &words, window);
        let per_topic: Vec<f64> = words
            .topics
            .iter()
            .map(|topic| self.measure.confirm(&stats, topic))
            .collect();
        Ok(Coherence {
            mean: mean(&per_topic),
            per_topic,
        })
    }
}

/// Each topic as corpus word numbers: words absent from the corpus dropped, then cut
/// to `topn` as gensim cuts them (only if the first topic is longer than `topn`, and
/// then every topic).
fn known_topics<I, T, W>(corpus: &Corpus, topics: I, topn: usize) -> Result<Vec<Vec<u32>>>
where
    I: IntoIterator<Item = T>,
    T: IntoIterator<Item = W>,
    W: AsRef<str>,
{
    let mut known = Vec::new();
    for (i, topic) in topics.into_iter().enumerate() {
        let ids: Vec<u32> = topic
            .into_iter()
            .filter_map(|w| corpus.id(w.as_ref()))
            .collect();
        if ids.is_empty() {
            return Err(Error::UnknownTopic { topic: i });
        }
        known.push(ids);
    }
    if known.is_empty() {
        return Err(Error::NoTopics);
    }
    if known[0].len() > topn {
        known.iter_mut().for_each(|t| t.truncate(topn));
    }
    Ok(known)
}

/// The distinct topic words, numbered from 0 in order of first appearance. Counts are
/// kept over these numbers only.
struct TopicWords {
    /// For each corpus word, its topic-word number, or `NONE`.
    number: Vec<u32>,
    /// Each topic as topic-word numbers, repeats kept.
    topics: Vec<Vec<usize>>,
    /// How many distinct topic words there are.
    len: usize,
}

impl TopicWords {
    fn new(corpus: &Corpus, topics: &[Vec<u32>]) -> TopicWords {
        let mut number = vec![NONE; corpus.vocabulary_size()];
        let mut len = 0u32;
        let topics = topics
            .iter()
            .map(|topic| {
                topic
                    .iter()
                    .map(|&id| {
                        let n = &mut number[id as usize];
                        if *n == NONE {
                            *n = len;
                            len += 1;
                        }
                        *n as usize
                    })
                    .collect()
            })
            .collect();
        TopicWords {
            number,
            topics,
            len: len as usize,
        }
    }
}

/// Co-occurrence counts for the pairs of distinct topic words that share a topic,
/// which are the only pairs a measure reads. They are kept as sorted adjacency lists,
/// so memory grows with the topics' sizes, not with the square of the number of topic
/// words.
struct PairCounts {
    /// Word `a`'s partners are `partner[start[a]..start[a + 1]]`, sorted.
    start: Vec<usize>,
    partner: Vec<u32>,
    /// Windows counted at `a`'s side of the pair; a pair's count is the sum of both
    /// sides' (see [`Accumulator::leave`]).
    count: Vec<u64>,
}

impl PairCounts {
    fn new(len: usize, topics: &[Vec<usize>]) -> PairCounts {
        let mut lists: Vec<Vec<u32>> = vec![Vec::new(); len];
        for topic in topics {
            for &a in topic {
                for &b in topic {
                    if a != b {
                        lists[a].push(b as u32);
                    }
                }
            }
        }
        let mut start = Vec::with_capacity(len + 1);
        let mut partner = Vec::new();
        start.push(0);
        for mut list in lists {
            list.sort_unstable();
            list.dedup();
            partner.extend(list);
            start.push(partner.len());
        }
        let count = vec![0; partner.len()];
        PairCounts {
            start,
            partner,
            count,
        }
    }

    /// Where `a`'s count for its partner `b` is kept, if they share a topic.
    fn position(&self, a: usize, b: usize) -> Option<usize> {
        let (lo, hi) = (self.start[a], self.start[a + 1]);
        self.partner[lo..hi]
            .binary_search(&(b as u32))
            .ok()
            .map(|i| lo + i)
    }

    /// Add `windows` to the pair (`a`, `b`) if they share a topic.
    fn add(&mut self, a: usize, b: usize, windows: u64) {
        if let Some(i) = self.position(a, b) {
            self.count[i] += windows;
        }
    }

    /// How many windows contain both `a` and `b`, two distinct words that share a topic.
    fn get(&self, a: usize, b: usize) -> u64 {
        let side = |x, y| self.count[self.position(x, y).expect("the words share a topic")];
        side(a, b) + side(b, a)
    }
}

/// Counts over the topic words, as gensim's accumulators keep them.
struct Stats {
    /// Documents (for `u_mass`) or sliding windows (for the others) counted.
    total: f64,
    /// For each topic word, how many of those contain it.
    occurrences: Vec<f64>,
    /// For each pair of words that share a topic, how many contain both.
    pairs: PairCounts,
}

impl Stats {
    /// How many documents or windows contain both words. For a word with itself, its
    /// occurrences, as the diagonal of gensim's symmetrised matrix holds.
    fn co(&self, a: usize, b: usize) -> f64 {
        if a == b {
            self.occurrences[a]
        } else {
            self.pairs.get(a, b) as f64
        }
    }
}

/// Count the topic words in the texts' windows, as gensim's
/// `WordOccurrenceAccumulator` does: each text gives its windows of `window` words, or
/// one window of the whole text when it is no longer than that (an empty text too),
/// and each window counts once. With no window (`u_mass`), every text is one window,
/// which is gensim's document-level count for `u_mass`.
///
/// gensim keeps a flag per word and moves the window by clearing the flag of the word
/// that leaves and setting the flag of the word that enters, so a repeated word is
/// cleared when its first copy leaves even if another copy is still in the window. A
/// word counts in a window if its flag is set. That is reproduced exactly here.
///
/// Rather than counting every pair in every window as gensim does, each word's flag is
/// tracked as runs of consecutive windows, and when a run ends, its overlap with every
/// run still open is added to those pairs' counts. The counts are the same; the work
/// is proportional to how often flags change, not to windows times pairs.
fn accumulate(corpus: &Corpus, words: &TopicWords, window: Option<usize>) -> Stats {
    let mut acc = Accumulator::new(words);
    // Windows so far; also the index of the window being entered.
    let mut t = 0u64;
    let mut ids: Vec<u32> = Vec::new();
    for text in corpus.texts() {
        ids.clear();
        ids.extend(text.iter().map(|&w| words.number[w as usize]));
        match window {
            Some(w) if ids.len() > w => {
                for &u in &ids[..w] {
                    acc.enter(u, t);
                }
                t += 1;
                for s in 1..=ids.len() - w {
                    let edge = ids[s - 1];
                    let last = ids[s + w - 1];
                    // gensim clears `edge`, then sets `last`; when they are the same
                    // word the flag ends up set.
                    if edge != last {
                        acc.leave(edge, t);
                    }
                    acc.enter(last, t);
                    t += 1;
                }
            }
            _ => {
                for &u in &ids {
                    acc.enter(u, t);
                }
                t += 1;
            }
        }
        acc.leave_all(t);
    }
    Stats {
        total: t as f64,
        occurrences: acc.occurrences.iter().map(|&c| c as f64).collect(),
        pairs: acc.pairs,
    }
}

/// The words whose flag is set, with the window each run started in.
struct Accumulator {
    present: Vec<usize>,
    /// Each word's position in `present`, or `usize::MAX` when its flag is clear.
    slot: Vec<usize>,
    /// The window each word's current run started in.
    since: Vec<u64>,
    occurrences: Vec<u64>,
    pairs: PairCounts,
}

impl Accumulator {
    fn new(words: &TopicWords) -> Accumulator {
        Accumulator {
            present: Vec::new(),
            slot: vec![usize::MAX; words.len],
            since: vec![0; words.len],
            occurrences: vec![0; words.len],
            pairs: PairCounts::new(words.len, &words.topics),
        }
    }

    /// Set word `u`'s flag from window `t` on (no change if it is set already, or if
    /// `u` is in no topic).
    fn enter(&mut self, u: u32, t: u64) {
        if u == NONE {
            return;
        }
        let u = u as usize;
        if self.slot[u] == usize::MAX {
            self.slot[u] = self.present.len();
            self.present.push(u);
            self.since[u] = t;
        }
    }

    /// Clear word `u`'s flag from window `t` on: its run covered windows `since..t`.
    /// Add the run's length to its occurrences, and its overlap with each run still
    /// open to that pair, on `u`'s side. Every overlap of two runs is counted once,
    /// when the first of them ends.
    fn leave(&mut self, u: u32, t: u64) {
        if u == NONE {
            return;
        }
        let u = u as usize;
        let i = self.slot[u];
        if i == usize::MAX {
            return;
        }
        self.present.swap_remove(i);
        if let Some(&moved) = self.present.get(i) {
            self.slot[moved] = i;
        }
        self.slot[u] = usize::MAX;
        let since = self.since[u];
        self.occurrences[u] += t - since;
        for &v in &self.present {
            self.pairs.add(u, v, t - since.max(self.since[v]));
        }
    }

    /// Clear every flag from window `t` on, at the end of a text.
    fn leave_all(&mut self, t: u64) {
        while let Some(&u) = self.present.last() {
            self.leave(u as u32, t);
        }
    }
}

impl Measure {
    /// One topic's coherence (its words as topic-word numbers): segment, confirm and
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
    let mut slots: Vec<usize> = Vec::new();
    let mut pos = Vec::with_capacity(topic.len());
    for &w in topic {
        let slot = match slots.iter().position(|&s| s == w) {
            Some(s) => s,
            None => {
                slots.push(w);
                slots.len() - 1
            }
        };
        pos.push(slot);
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
    use crate::tokenize;

    fn corpus(texts: &[&str]) -> Corpus {
        texts.iter().map(|d| tokenize(d)).collect()
    }

    /// Counts for one topic made of `words`, so every pair among them is kept.
    fn stats(corpus: &Corpus, words: &[&str], window: Option<usize>) -> Stats {
        let topics = known_topics(corpus, [words], usize::MAX).unwrap();
        accumulate(corpus, &TopicWords::new(corpus, &topics), window)
    }

    /// gensim's accumulator written directly: a flag per word, every pair of set flags
    /// counted in every window. The reference for `accumulate`.
    fn flag_scan(
        corpus: &Corpus,
        words: &TopicWords,
        window: Option<usize>,
    ) -> (u64, Vec<u64>, Vec<u64>) {
        let n = words.len;
        let none = n;
        let mut flags = vec![false; n + 1];
        let mut occ = vec![0u64; n];
        let mut co = vec![0u64; n * n];
        let mut total = 0;
        for text in corpus.texts() {
            let ids: Vec<usize> = text
                .iter()
                .map(|&w| match words.number[w as usize] {
                    NONE => none,
                    u => u as usize,
                })
                .collect();
            let w = window.unwrap_or(usize::MAX);
            let len = ids.len();
            let starts = if len >= w { 0..=len - w } else { 0..=0 };
            let mut started = false;
            let mut edge = 0;
            for s in starts {
                total += 1;
                let end = if len >= w { s + w } else { len };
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
                    for &b in &present {
                        if a != b {
                            co[a * n + b] += 1;
                        }
                    }
                }
            }
        }
        (total, occ, co)
    }

    #[test]
    fn u_mass_counts_documents() {
        // "cat" is in 2 of 3 docs and "ran" in 2; both are in the third.
        let c = corpus(&["the cat sat", "the dog ran", "a cat ran"]);
        let s = stats(&c, &["cat", "ran"], None);
        assert_eq!(s.total, 3.0);
        assert_eq!(s.occurrences, [2.0, 2.0]);
        assert_eq!(s.co(0, 1), 1.0);
        assert_eq!(s.co(1, 1), 2.0);
        let want = (((1.0 / 3.0) + EPSILON) / (2.0 / 3.0)).ln();
        assert!((log_conditional(&s, 0, 1) - want).abs() < 1e-12);
    }

    #[test]
    fn sliding_window_clears_a_repeated_word_as_gensim_does() {
        // Window 3 over "red apple red fruit": windows [red apple red] and
        // [apple red fruit]. Sliding clears "red" (the first copy leaves) even though
        // a copy is still in the window, so "red" is not counted in the second window.
        let c = corpus(&["red apple red fruit"]);
        let s = stats(&c, &["red", "apple", "fruit"], Some(3));
        assert_eq!(s.total, 2.0);
        assert_eq!(s.occurrences, [1.0, 2.0, 1.0]);
        assert_eq!(s.co(0, 1), 1.0);
        assert_eq!(s.co(1, 2), 1.0);
        assert_eq!(s.co(0, 2), 0.0);
    }

    #[test]
    fn short_and_empty_texts_are_one_window_each() {
        let c = corpus(&["dog", "", "dog ball"]);
        let s = stats(&c, &["dog", "ball"], Some(5));
        assert_eq!(s.total, 3.0);
        assert_eq!(s.occurrences, [2.0, 1.0]);
    }

    #[test]
    fn run_overlaps_match_a_window_by_window_count() {
        // Pseudo-random texts over a small vocabulary, so words repeat within windows,
        // with empty and short texts, and topics that leave some words out and share
        // others. Every count must equal gensim's flag scan.
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = |m: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % m
        };
        let vocab: Vec<String> = (0..12).map(|i| format!("w{i}")).collect();
        for round in 0..40 {
            let texts: Vec<Vec<&str>> = (0..1 + next(8))
                .map(|_| {
                    (0..next(30))
                        .map(|_| vocab[next(12) as usize].as_str())
                        .collect()
                })
                .collect();
            let c = Corpus::new(&texts);
            if c.vocabulary_size() == 0 {
                continue;
            }
            let topics: Vec<Vec<&str>> = (0..1 + next(4))
                .map(|_| {
                    (0..1 + next(5))
                        .map(|_| vocab[next(12) as usize].as_str())
                        .collect()
                })
                .collect();
            let Ok(known) = known_topics(&c, &topics, usize::MAX) else {
                continue;
            };
            let words = TopicWords::new(&c, &known);
            for window in [None, Some(1), Some(2), Some(3), Some(5), Some(10)] {
                let got = accumulate(&c, &words, window);
                let (total, occ, co) = flag_scan(&c, &words, window);
                let what = format!("round {round}, window {window:?}");
                assert_eq!(got.total, total as f64, "{what}: total");
                let occ: Vec<f64> = occ.iter().map(|&x| x as f64).collect();
                assert_eq!(got.occurrences, occ, "{what}: occurrences");
                for topic in &words.topics {
                    for &a in topic {
                        for &b in topic {
                            let want = if a == b {
                                occ[a]
                            } else {
                                co[a * words.len + b] as f64
                            };
                            assert_eq!(got.co(a, b), want, "{what}: pair {a} {b}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn segmentation_orders_match_gensim() {
        // s_one_pre pairs each later word with earlier ones; s_one_one uses all ordered pairs.
        let c = corpus(&["ant bee cow"]);
        let s = stats(&c, &["ant", "bee", "cow"], Some(3));
        assert!((pmi(&s, 0, 1) - pmi(&s, 1, 0)).abs() < 1e-15);
        // A one-word topic has no segments under u_mass or c_uci, so its mean is NaN.
        assert!(Measure::UMass.confirm(&s, &[0]).is_nan());
        assert!(Measure::CUci.confirm(&s, &[0]).is_nan());
    }

    #[test]
    fn missing_topic_words_are_dropped_and_all_missing_errors() {
        let c = corpus(&["red apple fruit", "dog ball"]);
        let model = CoherenceModel::new(&c, Measure::UMass);
        let got = model
            .score([vec!["red", "zebra", "apple"], vec!["dog", "ball"]])
            .unwrap();
        assert_eq!(got.per_topic.len(), 2);
        let without = model.score([["red", "apple"], ["dog", "ball"]]).unwrap();
        assert_eq!(got, without);
        let err = model.score([["zebra"]]).unwrap_err();
        assert_eq!(err, Error::UnknownTopic { topic: 0 });
        assert_eq!(
            err.to_string(),
            "topic 0 has no word that occurs in the texts"
        );
    }

    #[test]
    fn truncation_follows_the_first_topic() {
        let c = corpus(&["ant bee cow dog eel"]);
        let long = ["ant", "bee", "cow", "dog"];
        let model = |topn| CoherenceModel::new(&c, Measure::CUci).with_topn(topn);
        // The first topic has 2 words, not more than topn 3, so no topic is cut: the
        // second keeps all 4 words, as it does with topn 4.
        let mixed = [&["ant", "bee"][..], &long];
        assert_eq!(
            model(3).score(mixed).unwrap(),
            model(4).score(mixed).unwrap()
        );
        // With the long topic first it is cut to 3 words.
        assert_eq!(
            model(3).score([long]).unwrap(),
            model(3).score([["ant", "bee", "cow"]]).unwrap()
        );
    }

    #[test]
    fn one_corpus_serves_many_models_and_topic_sets() {
        let c = corpus(&["red apple fruit sweet", "dog ball park", "apple fruit tree"]);
        let a = [["apple", "fruit"], ["dog", "ball"]];
        let b = [["fruit", "sweet"], ["park", "dog"]];
        for measure in Measure::ALL {
            let model = CoherenceModel::new(&c, measure);
            let both = model.score(a.iter().chain(&b)).unwrap();
            let first = model.score(a).unwrap();
            let second = model.score(b).unwrap();
            // Each topic's score depends only on its own words.
            assert_eq!(both.per_topic[..2], first.per_topic[..], "{measure}");
            assert_eq!(both.per_topic[2..], second.per_topic[..], "{measure}");
            assert_eq!(first.mean, mean(&first.per_topic));
        }
    }

    #[test]
    fn rejects_bad_parameters() {
        let c = corpus(&["ant bee"]);
        let topics = [["ant"]];
        let err = |model: CoherenceModel| model.score(topics).unwrap_err();
        assert_eq!(
            err(CoherenceModel::new(&c, Measure::CV).with_window_size(0)),
            Error::ZeroParameter("window_size")
        );
        assert_eq!(
            err(CoherenceModel::new(&c, Measure::CUci).with_topn(0)),
            Error::ZeroParameter("topn")
        );
        let empty = Corpus::default();
        assert_eq!(
            err(CoherenceModel::new(&empty, Measure::UMass)),
            Error::EmptyCorpus
        );
        assert_eq!(
            CoherenceModel::new(&c, Measure::UMass)
                .score(Vec::<Vec<&str>>::new())
                .unwrap_err(),
            Error::NoTopics
        );
        // u_mass has no window, so a window of 0 is ignored, as gensim ignores it.
        let u_mass = CoherenceModel::new(&c, Measure::UMass).with_window_size(0);
        assert_eq!(u_mass.window_size(), None);
        assert!(u_mass.score(topics).is_ok());
    }

    #[test]
    fn measures_parse_and_print_gensim_names() {
        for m in Measure::ALL {
            assert_eq!(m.name().parse::<Measure>().unwrap(), m);
            assert_eq!(m.to_string(), m.name());
        }
        assert_eq!(
            "c_w2v".parse::<Measure>().unwrap_err(),
            Error::UnknownMeasure("c_w2v".into())
        );
        let c = corpus(&["a b"]);
        assert_eq!(
            CoherenceModel::new(&c, Measure::CV).window_size(),
            Some(110)
        );
        assert_eq!(
            CoherenceModel::new(&c, Measure::CNpmi).window_size(),
            Some(10)
        );
        assert_eq!(
            CoherenceModel::new(&c, Measure::CUci)
                .with_window_size(4)
                .window_size(),
            Some(4)
        );
        assert_eq!(CoherenceModel::new(&c, Measure::CUci).topn(), 20);
    }
}
