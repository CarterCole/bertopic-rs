//! scikit-learn's `CountVectorizer`, as BERTopic uses it.
//!
//! The analyzer follows scikit-learn 1.9: lowercase the text, find runs of Unicode
//! word characters of at least two characters (`(?u)\b\w\w+\b`, with Python's `\w`),
//! drop stop words, then join the remaining tokens into n-grams. The vocabulary is
//! sorted by code point, and `min_df`, `max_df` and `max_features` prune it as they
//! do in scikit-learn. The one deliberate difference is the choice among terms tied
//! at the `max_features` cut; see the crate docs.

use std::collections::{BTreeMap, HashMap, HashSet};

use crate::{Csr, Error, Result, Vectorizer};

use crate::vectorizers::tables::{ENGLISH_STOP_WORDS, WORD_RANGES};

/// A document-frequency bound, as scikit-learn reads it: an integer is a number of
/// documents, a float is a fraction of the documents.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Bound {
    /// A number of documents.
    Count(usize),
    /// A fraction of the documents, in `[0, 1]`.
    Fraction(f64),
}

impl Bound {
    /// The bound as a document count for a corpus of `n_docs` documents.
    fn docs(self, n_docs: usize) -> f64 {
        match self {
            Bound::Count(c) => c as f64,
            Bound::Fraction(f) => f * n_docs as f64,
        }
    }
}

/// The `stop_words` parameter: none, scikit-learn's English list, or a custom set.
#[derive(Clone, Debug, Default)]
pub enum StopWords {
    /// No stop-word filtering (scikit-learn's default, and BERTopic's).
    #[default]
    None,
    /// `stop_words="english"`: scikit-learn's `ENGLISH_STOP_WORDS`.
    English,
    /// Tokens to drop. They are compared with the lowercased tokens, as scikit-learn
    /// does, so list them in lowercase.
    Custom(HashSet<String>),
}

/// scikit-learn's `CountVectorizer` with its default parameters.
///
/// Set the public fields to change a parameter, then call `fit_transform`, for example
/// `let mut cv = CountVectorizer::default(); cv.stop_words = StopWords::English;`.
#[derive(Clone, Debug)]
pub struct CountVectorizer {
    /// Lowercase the text before tokenising (`lowercase`).
    pub lowercase: bool,
    /// Smallest and largest n-gram length (`ngram_range`); `(1, 1)` gives words.
    pub ngram_range: (usize, usize),
    /// Stop words to drop before n-grams are formed (`stop_words`).
    pub stop_words: StopWords,
    /// Drop terms in fewer documents than this (`min_df`).
    pub min_df: Bound,
    /// Drop terms in more documents than this (`max_df`).
    pub max_df: Bound,
    /// Keep only the this many most frequent terms (`max_features`).
    pub max_features: Option<usize>,
    vocabulary: Vec<String>,
    index: HashMap<String, usize>,
    fitted: bool,
}

impl Default for CountVectorizer {
    fn default() -> Self {
        CountVectorizer {
            lowercase: true,
            ngram_range: (1, 1),
            stop_words: StopWords::None,
            min_df: Bound::Count(1),
            max_df: Bound::Fraction(1.0),
            max_features: None,
            vocabulary: Vec::new(),
            index: HashMap::new(),
            fitted: false,
        }
    }
}

impl CountVectorizer {
    /// A vectorizer with scikit-learn's defaults.
    pub fn new() -> Self {
        Self::default()
    }

    fn check_params(&self) -> Result<()> {
        let (lo, hi) = self.ngram_range;
        if lo < 1 || lo > hi {
            return Err(Error::Param(format!(
                "ngram_range ({lo}, {hi}): the lower boundary must be at least 1 and not above the upper"
            )));
        }
        for (name, bound) in [("min_df", self.min_df), ("max_df", self.max_df)] {
            if let Bound::Fraction(f) = bound
                && !(0.0..=1.0).contains(&f)
            {
                return Err(Error::Param(format!(
                    "{name} as a fraction must be in [0, 1], got {f}"
                )));
            }
        }
        if self.max_features == Some(0) {
            return Err(Error::Param("max_features must be at least 1".into()));
        }
        Ok(())
    }

    fn is_stop(&self, token: &str) -> bool {
        match &self.stop_words {
            StopWords::None => false,
            StopWords::English => ENGLISH_STOP_WORDS.binary_search(&token).is_ok(),
            StopWords::Custom(words) => words.contains(token),
        }
    }

    /// The features (n-grams) of one document, with repeats, as scikit-learn's analyzer
    /// yields them.
    fn features(&self, doc: &str) -> Vec<String> {
        let text = if self.lowercase {
            doc.to_lowercase()
        } else {
            doc.to_string()
        };
        // `\b\w\w+\b` matches each maximal run of word characters of length two or more.
        let tokens: Vec<String> = text
            .split(|c: char| !is_word_char(c))
            .filter(|t| t.chars().take(2).count() == 2 && !self.is_stop(t))
            .map(str::to_string)
            .collect();
        ngrams(tokens, self.ngram_range)
    }

    /// The features of one document with their counts, sorted by feature.
    fn count_doc(&self, doc: &str) -> BTreeMap<String, u64> {
        let mut counts = BTreeMap::new();
        for feature in self.features(doc) {
            *counts.entry(feature).or_insert(0) += 1;
        }
        counts
    }
}

/// scikit-learn's `_word_ngrams`: unigrams first when `min_n` is 1, then each n-gram
/// length in turn, joined with single spaces.
fn ngrams(tokens: Vec<String>, (min_n, max_n): (usize, usize)) -> Vec<String> {
    if max_n == 1 {
        return tokens;
    }
    let mut out = Vec::new();
    let mut lo = min_n;
    if lo == 1 {
        out.extend(tokens.iter().cloned());
        lo = 2;
    }
    let n = tokens.len();
    for k in lo..=max_n.min(n) {
        for i in 0..=(n - k) {
            out.push(tokens[i..i + k].join(" "));
        }
    }
    out
}

/// Whether `c` is a word character for Python's `re` in str patterns: a letter, a
/// digit of any kind, or an underscore. Combining marks are not.
pub(crate) fn is_word_char(c: char) -> bool {
    if c.is_ascii() {
        return c.is_ascii_alphanumeric() || c == '_';
    }
    let cp = c as u32;
    WORD_RANGES
        .binary_search_by(|&(lo, hi)| {
            if hi < cp {
                std::cmp::Ordering::Less
            } else if lo > cp {
                std::cmp::Ordering::Greater
            } else {
                std::cmp::Ordering::Equal
            }
        })
        .is_ok()
}

impl Vectorizer for CountVectorizer {
    /// Learn the vocabulary from `docs` and return their counts (documents x terms).
    ///
    /// Terms are pruned by `min_df`, then `max_df`, then `max_features` (the most
    /// frequent overall), and the survivors are sorted by code point.
    fn fit_transform(&mut self, docs: &[&str]) -> Result<Csr> {
        self.check_params()?;
        let n_docs = docs.len();
        let min_doc = self.min_df.docs(n_docs);
        let max_doc = self.max_df.docs(n_docs);
        if max_doc < min_doc {
            return Err(Error::Param(
                "max_df corresponds to fewer documents than min_df".into(),
            ));
        }

        let per_doc: Vec<BTreeMap<String, u64>> = docs.iter().map(|d| self.count_doc(d)).collect();

        // Document frequency and total count of every term, in sorted order.
        let mut stats: BTreeMap<&str, (usize, u64)> = BTreeMap::new();
        for doc in &per_doc {
            for (term, &count) in doc {
                let e = stats.entry(term.as_str()).or_insert((0, 0));
                e.0 += 1;
                e.1 += count;
            }
        }
        if stats.is_empty() {
            return Err(Error::Other(
                "empty vocabulary; perhaps the documents only contain stop words".into(),
            ));
        }
        let terms: Vec<(&str, usize, u64)> =
            stats.iter().map(|(t, &(df, tf))| (*t, df, tf)).collect();

        let mut keep: Vec<bool> = terms
            .iter()
            .map(|&(_, df, _)| {
                let df = df as f64;
                df <= max_doc && df >= min_doc
            })
            .collect();

        if let Some(limit) = self.max_features {
            let masked: Vec<usize> = (0..terms.len()).filter(|&j| keep[j]).collect();
            if masked.len() > limit {
                // Most frequent first. The sort is stable, so ties keep vocabulary order;
                // scikit-learn's unstable argsort picks differently among ties.
                let mut ranked = masked;
                ranked.sort_by_key(|&j| std::cmp::Reverse(terms[j].2));
                keep.iter_mut().for_each(|k| *k = false);
                for &j in &ranked[..limit] {
                    keep[j] = true;
                }
            }
        }

        let kept: Vec<usize> = (0..terms.len()).filter(|&j| keep[j]).collect();
        if kept.is_empty() {
            return Err(Error::Other(
                "After pruning, no terms remain. Try a lower min_df or a higher max_df.".into(),
            ));
        }
        // Old term index to new column. Columns follow sorted order, so each row's
        // columns stay increasing when the rows are walked in term order.
        let term_index: HashMap<&str, usize> =
            terms.iter().enumerate().map(|(j, t)| (t.0, j)).collect();
        let mut column = vec![usize::MAX; terms.len()];
        for (new, &old) in kept.iter().enumerate() {
            column[old] = new;
        }

        let mut indptr = Vec::with_capacity(n_docs + 1);
        indptr.push(0);
        let mut indices = Vec::new();
        let mut values = Vec::new();
        for doc in &per_doc {
            for (term, &count) in doc {
                let j = term_index[term.as_str()];
                if keep[j] {
                    indices.push(column[j]);
                    values.push(count as f64);
                }
            }
            indptr.push(indices.len());
        }

        self.vocabulary = kept.iter().map(|&j| terms[j].0.to_string()).collect();
        self.index = self
            .vocabulary
            .iter()
            .enumerate()
            .map(|(j, t)| (t.clone(), j))
            .collect();
        self.fitted = true;
        Csr::new(n_docs, self.vocabulary.len(), indptr, indices, values)
    }

    /// Counts of `docs` over the fitted vocabulary. Terms outside it are ignored.
    fn transform(&self, docs: &[&str]) -> Result<Csr> {
        if !self.fitted {
            return Err(Error::NotFitted("CountVectorizer"));
        }
        let mut indptr = Vec::with_capacity(docs.len() + 1);
        indptr.push(0);
        let mut indices = Vec::new();
        let mut values = Vec::new();
        for doc in docs {
            let mut counts: BTreeMap<usize, u64> = BTreeMap::new();
            for feature in self.features(doc) {
                if let Some(&j) = self.index.get(&feature) {
                    *counts.entry(j).or_insert(0) += 1;
                }
            }
            for (j, count) in counts {
                indices.push(j);
                values.push(count as f64);
            }
            indptr.push(indices.len());
        }
        Csr::new(docs.len(), self.vocabulary.len(), indptr, indices, values)
    }

    fn vocabulary(&self) -> &[String] {
        &self.vocabulary
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fit(cv: &mut CountVectorizer, docs: &[&str]) -> (Vec<String>, Vec<Vec<f64>>) {
        let c = cv.fit_transform(docs).unwrap();
        (cv.vocabulary().to_vec(), c.to_dense())
    }

    #[test]
    fn tokens_are_word_runs_of_two_or_more() {
        let cv = CountVectorizer::default();
        // "I" and "a", "b" are single characters, so they are dropped; "can't" splits at the apostrophe.
        assert_eq!(
            cv.features("I can't stop, a-b x_y 3rd"),
            ["can", "stop", "x_y", "3rd"]
        );
    }

    #[test]
    fn word_characters_follow_python() {
        assert!(is_word_char('é'));
        assert!(is_word_char('_'));
        assert!(is_word_char('ß'));
        assert!(is_word_char('٣'));
        assert!(is_word_char('²'));
        assert!(is_word_char('Ⅻ'));
        assert!(is_word_char('中'));
        assert!(!is_word_char('-'));
        assert!(!is_word_char('\u{0301}'));
        assert!(
            !is_word_char('ि'),
            "Devanagari vowel sign is a mark, not a word character"
        );
        assert!(!is_word_char('😀'));
    }

    #[test]
    fn ngrams_follow_scikit_learn_order() {
        let cv = CountVectorizer {
            ngram_range: (1, 2),
            ..Default::default()
        };
        assert_eq!(
            cv.features("big red fox"),
            ["big", "red", "fox", "big red", "red fox"]
        );
        let cv = CountVectorizer {
            ngram_range: (2, 3),
            ..Default::default()
        };
        assert_eq!(
            cv.features("big red fox"),
            ["big red", "red fox", "big red fox"]
        );
    }

    #[test]
    fn stop_words_are_removed_before_ngrams() {
        let cv = CountVectorizer {
            ngram_range: (2, 2),
            stop_words: StopWords::English,
            ..Default::default()
        };
        assert_eq!(cv.features("the bread and the soup"), ["bread soup"]);
    }

    #[test]
    fn min_df_fraction_is_a_share_of_documents() {
        // 4 documents: a fraction of 0.5 means at least 2 documents.
        let docs = ["apple pear", "apple fig", "kiwi fig", "lime"];
        let mut cv = CountVectorizer {
            min_df: Bound::Fraction(0.5),
            ..Default::default()
        };
        let (vocab, _) = fit(&mut cv, &docs);
        assert_eq!(vocab, ["apple", "fig"]);
    }

    #[test]
    fn max_df_count_and_fraction() {
        let docs = ["a1 b1", "a1 c1", "a1 d1", "e1 f1"];
        let mut cv = CountVectorizer {
            max_df: Bound::Count(2),
            ..Default::default()
        };
        let (vocab, _) = fit(&mut cv, &docs);
        assert!(!vocab.contains(&"a1".to_string()));
        assert!(vocab.contains(&"b1".to_string()));
        let mut cv = CountVectorizer {
            max_df: Bound::Fraction(0.5),
            ..Default::default()
        };
        let (vocab, _) = fit(&mut cv, &docs);
        assert!(!vocab.contains(&"a1".to_string()));
    }

    #[test]
    fn max_features_keeps_the_most_frequent_terms() {
        let docs = ["red red red blue blue green"];
        let mut cv = CountVectorizer {
            max_features: Some(2),
            ..Default::default()
        };
        let (vocab, counts) = fit(&mut cv, &docs);
        assert_eq!(vocab, ["blue", "red"]);
        assert_eq!(counts, vec![vec![2.0, 3.0]]);
    }

    #[test]
    fn transform_ignores_unseen_terms_and_needs_a_fit() {
        let mut cv = CountVectorizer::default();
        assert!(matches!(cv.transform(&["x"]), Err(Error::NotFitted(_))));
        cv.fit_transform(&["cat dog", "dog bird"]).unwrap();
        assert_eq!(cv.vocabulary(), ["bird", "cat", "dog"]);
        // "fish" is not in the vocabulary and is ignored.
        let c = cv.transform(&["dog dog fish cat"]).unwrap();
        assert_eq!(c.to_dense(), vec![vec![0.0, 1.0, 2.0]]);
    }

    #[test]
    fn errors_match_scikit_learn() {
        let mut cv = CountVectorizer::default();
        assert!(
            cv.fit_transform(&["a b"]).is_err(),
            "single letters leave an empty vocabulary"
        );
        let mut cv = CountVectorizer {
            min_df: Bound::Count(5),
            max_df: Bound::Count(2),
            ..Default::default()
        };
        assert!(cv.fit_transform(&["aa bb cc"]).is_err());
        let mut cv = CountVectorizer {
            ngram_range: (2, 1),
            ..Default::default()
        };
        assert!(cv.fit_transform(&["aa bb"]).is_err());
        let mut cv = CountVectorizer {
            max_df: Bound::Fraction(1.5),
            ..Default::default()
        };
        assert!(cv.fit_transform(&["aa bb"]).is_err());
    }
}
