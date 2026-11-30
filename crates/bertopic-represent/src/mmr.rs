//! MaximalMarginalRelevance: keep the topic words that are relevant to the topic and
//! different from each other, following BERTopic 0.17.4's `representation/_mmr.py`.
//!
//! The topic's words are embedded one by one, and the topic is embedded as its words
//! joined by spaces. The first word chosen is the one most similar to that embedding.
//! Each later word maximises `(1 - diversity) * similarity to the topic - diversity *
//! largest similarity to a word already chosen`. The result keeps the input's words and
//! scores, in the input's order, and drops the rest.

use bertopic_core::{Embedder, Error, Matrix, Representation, Result, TopicContext, TopicWords};

/// Maximal marginal relevance over each topic's words, with BERTopic's defaults.
#[derive(Clone, Debug, PartialEq)]
pub struct MaximalMarginalRelevance {
    /// How diverse the kept words are, from 0 (no diversity) to 1.
    pub diversity: f64,
    /// The number of words to keep per topic.
    pub top_n_words: usize,
}

impl Default for MaximalMarginalRelevance {
    fn default() -> Self {
        MaximalMarginalRelevance { diversity: 0.1, top_n_words: 10 }
    }
}

impl Representation for MaximalMarginalRelevance {
    /// Keep, for each topic in `current`, the words MMR selects (in `current`'s order).
    /// Without an embedder BERTopic returns the topics unchanged, and so does this.
    fn extract(&self, ctx: &TopicContext<'_>, current: &TopicWords) -> Result<TopicWords> {
        let Some(embedder) = ctx.embedder else {
            return Ok(current.clone());
        };
        let mut out = TopicWords::new();
        for (&topic, topic_words) in current {
            let words: Vec<String> = topic_words.iter().map(|(word, _)| word.clone()).collect();
            let kept = self.select(embedder, &words)?;
            let filtered = topic_words.iter().filter(|(word, _)| kept.contains(word)).cloned().collect();
            out.insert(topic, filtered);
        }
        Ok(out)
    }
}

impl MaximalMarginalRelevance {
    /// The words MMR keeps out of `words`, in selection order.
    fn select(&self, embedder: &dyn Embedder, words: &[String]) -> Result<Vec<String>> {
        let refs: Vec<&str> = words.iter().map(String::as_str).collect();
        let word_embeddings = embedder.embed(&refs)?;
        let joined = words.join(" ");
        let topic_embedding = embedder.embed(&[joined.as_str()])?;
        mmr(topic_embedding.row(0), &word_embeddings, words, self.diversity, self.top_n_words)
    }
}

/// Maximal marginal relevance over `words`, as BERTopic's `mmr` function computes it.
///
/// `doc_embedding` is the topic's embedding and `word_embeddings` has one row per word.
/// Returns `top_n` words, the first being the one most similar to `doc_embedding`.
/// Errors if there are no words, or fewer words than `top_n`.
pub fn mmr(doc_embedding: &[f32], word_embeddings: &Matrix, words: &[String], diversity: f64, top_n: usize) -> Result<Vec<String>> {
    let n = words.len();
    if n == 0 {
        return Err(Error::Param("MMR needs at least one word".into()));
    }
    if word_embeddings.rows() != n {
        return Err(Error::Shape(format!("{} words but {} word embeddings", n, word_embeddings.rows())));
    }
    let word_doc: Vec<f64> = (0..n).map(|i| cosine(word_embeddings.row(i), doc_embedding)).collect();
    let mut word_word = vec![vec![0f64; n]; n];
    for i in 0..n {
        for j in i..n {
            let s = cosine(word_embeddings.row(i), word_embeddings.row(j));
            word_word[i][j] = s;
            word_word[j][i] = s;
        }
    }

    let first = argmax(&word_doc, 0..n).expect("n > 0");
    let mut keywords = vec![first];
    let mut candidates: Vec<usize> = (0..n).filter(|&i| i != first).collect();
    for _ in 1..top_n {
        if candidates.is_empty() {
            return Err(Error::Param(format!("MMR needs at least {top_n} words, got {n}")));
        }
        let score: Vec<f64> = candidates
            .iter()
            .map(|&c| {
                let target = keywords.iter().map(|&k| word_word[c][k]).fold(f64::NEG_INFINITY, f64::max);
                (1.0 - diversity) * word_doc[c] - diversity * target
            })
            .collect();
        let best = argmax(&score, 0..candidates.len()).expect("candidates is non-empty");
        keywords.push(candidates.remove(best));
    }
    Ok(keywords.into_iter().map(|i| words[i].clone()).collect())
}

/// Cosine similarity of two vectors, 0 when either has zero length (as scikit-learn's
/// `cosine_similarity` gives).
pub(crate) fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let (mut dot, mut norm_a, mut norm_b) = (0f64, 0f64, 0f64);
    for (&x, &y) in a.iter().zip(b) {
        let (x, y) = (f64::from(x), f64::from(y));
        dot += x * y;
        norm_a += x * x;
        norm_b += y * y;
    }
    if norm_a == 0.0 || norm_b == 0.0 {
        0.0
    } else {
        dot / (norm_a.sqrt() * norm_b.sqrt())
    }
}

/// The index in `range` of the first largest value, as `numpy.argmax` picks it.
fn argmax(values: &[f64], range: std::ops::Range<usize>) -> Option<usize> {
    let mut best: Option<usize> = None;
    for i in range {
        match best {
            Some(b) if values[i] <= values[b] => {}
            _ => best = Some(i),
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn argmax_takes_the_first_of_equal_values() {
        assert_eq!(argmax(&[0.5, 0.9, 0.9, 0.1], 0..4), Some(1));
        assert_eq!(argmax(&[], 0..0), None);
    }

    #[test]
    fn zero_diversity_keeps_the_most_similar_words() {
        // Word 0 is closest to the topic; words 1 and 2 are next, and 1 is a copy of 0.
        let words: Vec<String> = ["a", "b", "c"].iter().map(|s| s.to_string()).collect();
        let emb = Matrix::from_rows(&[vec![1.0, 0.0], vec![1.0, 0.0], vec![0.0, 1.0]]).unwrap();
        let picked = mmr(&[1.0, 0.1], &emb, &words, 0.0, 2).unwrap();
        assert_eq!(picked, vec!["a", "b"]);
        let diverse = mmr(&[1.0, 0.1], &emb, &words, 1.0, 2).unwrap();
        assert_eq!(diverse, vec!["a", "c"]);
    }

    #[test]
    fn cosine_of_a_zero_vector_is_zero() {
        assert_eq!(cosine(&[0.0, 0.0], &[1.0, 2.0]), 0.0);
    }
}
