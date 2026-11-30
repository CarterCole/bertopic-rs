//! The reference texts, interned once.

use std::collections::HashMap;
use std::fmt;

/// The reference texts that coherence is measured against, with their dictionary.
///
/// gensim's `CoherenceModel` takes tokenised `texts` and a `Dictionary` built from
/// them. A `Corpus` holds both: it numbers every distinct word once and keeps each
/// text as word numbers, so scoring any number of topic sets, measures and window
/// sizes against it never hashes the texts' words again. Its vocabulary is every word
/// in the texts, as `Dictionary(texts)` holds.
///
/// Build it from any iterator of tokenised texts, such as `&[Vec<String>]`, or collect
/// it from an iterator of token lists:
///
/// ```
/// use topic_coherence::{Corpus, tokenize};
///
/// let corpus: Corpus = ["The cat sat.", "The dog ran."].iter().map(|d| tokenize(d)).collect();
/// assert_eq!(corpus.len(), 2);
/// assert_eq!(corpus.num_tokens(), 6);
/// assert_eq!(corpus.vocabulary_size(), 5);
/// assert!(corpus.contains("cat"));
/// ```
#[derive(Clone, Default)]
pub struct Corpus {
    /// Each distinct word's number.
    ids: HashMap<String, u32>,
    /// Every text's word numbers, one text after another.
    tokens: Vec<u32>,
    /// Where each text ends in `tokens`; text `i` starts where text `i - 1` ends.
    ends: Vec<usize>,
}

impl Corpus {
    /// A corpus of these tokenised texts, in order.
    pub fn new<I, T, W>(texts: I) -> Corpus
    where
        I: IntoIterator<Item = T>,
        T: IntoIterator<Item = W>,
        W: AsRef<str>,
    {
        texts.into_iter().collect()
    }

    /// Add one tokenised text at the end.
    ///
    /// # Panics
    ///
    /// If the corpus would hold more than `u32::MAX` distinct words.
    pub fn push<T, W>(&mut self, text: T)
    where
        T: IntoIterator<Item = W>,
        W: AsRef<str>,
    {
        for word in text {
            let word = word.as_ref();
            let id = match self.ids.get(word) {
                Some(&id) => id,
                None => {
                    let id = u32::try_from(self.ids.len())
                        .expect("a corpus holds at most u32::MAX distinct words");
                    self.ids.insert(word.to_owned(), id);
                    id
                }
            };
            self.tokens.push(id);
        }
        self.ends.push(self.tokens.len());
    }

    /// The number of texts.
    pub fn len(&self) -> usize {
        self.ends.len()
    }

    /// Whether there are no texts. A corpus of empty texts is not empty.
    pub fn is_empty(&self) -> bool {
        self.ends.is_empty()
    }

    /// The number of words in all the texts, counting repeats.
    pub fn num_tokens(&self) -> usize {
        self.tokens.len()
    }

    /// The number of distinct words in the texts.
    pub fn vocabulary_size(&self) -> usize {
        self.ids.len()
    }

    /// Whether `word` occurs in any text. A topic word that does not is dropped from
    /// its topic before scoring, as gensim drops it.
    pub fn contains(&self, word: &str) -> bool {
        self.ids.contains_key(word)
    }

    /// The number of `word`, if it occurs in the texts.
    pub(crate) fn id(&self, word: &str) -> Option<u32> {
        self.ids.get(word).copied()
    }

    /// Each text as word numbers.
    pub(crate) fn texts(&self) -> impl Iterator<Item = &[u32]> {
        let starts = std::iter::once(0).chain(self.ends.iter().copied());
        starts
            .zip(&self.ends)
            .map(|(start, &end)| &self.tokens[start..end])
    }
}

impl<T, W> FromIterator<T> for Corpus
where
    T: IntoIterator<Item = W>,
    W: AsRef<str>,
{
    fn from_iter<I: IntoIterator<Item = T>>(texts: I) -> Corpus {
        let mut corpus = Corpus::default();
        corpus.extend(texts);
        corpus
    }
}

impl<T, W> Extend<T> for Corpus
where
    T: IntoIterator<Item = W>,
    W: AsRef<str>,
{
    fn extend<I: IntoIterator<Item = T>>(&mut self, texts: I) {
        for text in texts {
            self.push(text);
        }
    }
}

impl fmt::Debug for Corpus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Corpus")
            .field("texts", &self.len())
            .field("tokens", &self.num_tokens())
            .field("vocabulary", &self.vocabulary_size())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::Corpus;

    #[test]
    fn numbers_words_once_and_keeps_text_boundaries() {
        let texts = vec![vec!["a", "b", "a"], vec![], vec!["c", "b"]];
        let corpus = Corpus::new(&texts);
        assert_eq!(corpus.len(), 3);
        assert_eq!(corpus.num_tokens(), 5);
        assert_eq!(corpus.vocabulary_size(), 3);
        let got: Vec<&[u32]> = corpus.texts().collect();
        assert_eq!(got, [&[0, 1, 0][..], &[], &[2, 1]]);
        assert_eq!(corpus.id("b"), Some(1));
        assert!(!corpus.contains("d"));
        assert!(!corpus.is_empty());
        assert!(Corpus::default().is_empty());
        assert_eq!(
            format!("{corpus:?}"),
            "Corpus { texts: 3, tokens: 5, vocabulary: 3 }"
        );
    }

    #[test]
    fn builds_from_owned_borrowed_and_collected_texts() {
        let owned: Vec<Vec<String>> = vec![vec!["x".into(), "y".into()]];
        let a = Corpus::new(&owned);
        let b = Corpus::new(owned.clone());
        let c: Corpus = [["x", "y"]].into_iter().collect();
        for corpus in [a, b, c] {
            assert_eq!(corpus.texts().next().unwrap(), &[0, 1]);
        }
    }
}
