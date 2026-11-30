//! `approximate_distribution`: BERTopic's post-hoc topic distribution of each
//! document. Windows of tokens slide over the document; each window's c-TF-IDF
//! similarity to every topic is summed over the document and normalised.

use bertopic_core::{Error, Matrix, Result, OUTLIER};

use crate::model::BERTopic;
use crate::text::{cosine_dense, cosine_sparse, default_tokenize, norm};

/// BERTopic's `approximate_distribution` arguments.
#[derive(Clone, Debug, PartialEq)]
pub struct DistributionOptions {
    /// Tokens per window.
    pub window: usize,
    /// Tokens the window moves each step.
    pub stride: usize,
    /// Similarities below this count as zero.
    pub min_similarity: f64,
    /// Documents per batch. Only bounds memory: the result does not depend on it.
    pub batch_size: usize,
    /// Whether to add partial windows at the start, so the first tokens count fully.
    pub padding: bool,
    /// Compare windows with the topic embeddings through the embedder, not c-TF-IDF.
    pub use_embedding_model: bool,
}

impl Default for DistributionOptions {
    fn default() -> DistributionOptions {
        DistributionOptions {
            window: 4,
            stride: 1,
            min_similarity: 0.1,
            batch_size: 1000,
            padding: false,
            use_embedding_model: false,
        }
    }
}

/// The token windows of one document (BERTopic's `token_sets`). A document shorter
/// than the window is one window, however short it is.
fn token_sets<'a>(tokens: &[&'a str], opts: &DistributionOptions) -> Vec<Vec<&'a str>> {
    let (window, stride) = (opts.window, opts.stride);
    if tokens.len() < window {
        return vec![tokens.to_vec()];
    }
    let mut sets: Vec<Vec<&str>> = Vec::new();
    for start in (0..tokens.len()).step_by(stride) {
        let end = (start + window).min(tokens.len());
        if opts.padding || end - start == window {
            sets.push(tokens[start..end].to_vec());
        }
    }
    if opts.padding {
        let steps = window.div_ceil(stride) - 1;
        let mut padded: Vec<Vec<&str>> = (0..steps)
            .map(|i| {
                let k = window - (steps - i) * stride;
                tokens[..k.min(tokens.len())].to_vec()
            })
            .collect();
        padded.append(&mut sets);
        sets = padded;
    }
    sets
}

impl BERTopic {
    /// The topic distribution of each document, one row per document and one column
    /// per topic, excluding the outlier topic. Each row sums to one, or is all zeros
    /// when no window is similar enough to any topic.
    pub fn approximate_distribution(&self, docs: &[&str], opts: &DistributionOptions) -> Result<Matrix> {
        if opts.window == 0 || opts.stride == 0 || opts.batch_size == 0 {
            return Err(Error::Param("window, stride and batch_size must be at least 1".to_string()));
        }
        let f = self.fitted()?;
        let outliers = usize::from(f.topic_ids.first() == Some(&OUTLIER));
        let n_topics = f.topic_ids.len() - outliers;
        let mut out = Vec::with_capacity(docs.len() * n_topics);
        for batch in docs.chunks(opts.batch_size) {
            let mut sentences: Vec<String> = Vec::new();
            let mut spans: Vec<(usize, usize)> = Vec::with_capacity(batch.len());
            for doc in batch {
                let tokens = default_tokenize(doc);
                let start = sentences.len();
                for set in token_sets(&tokens, opts) {
                    sentences.push(set.join(" "));
                }
                spans.push((start, sentences.len()));
            }
            let similarity = self.window_similarity(&sentences, outliers, opts)?;
            for &(start, end) in &spans {
                // An empty span takes the next window too, as BERTopic's slice does.
                let end = if start == end { end + 1 } else { end };
                let mut row = vec![0f64; n_topics];
                for window in &similarity[start.min(similarity.len())..end.min(similarity.len())] {
                    for (r, s) in row.iter_mut().zip(window) {
                        *r += s;
                    }
                }
                let total: f64 = row.iter().sum();
                if total > 0.0 {
                    row.iter_mut().for_each(|r| *r /= total);
                }
                out.extend(row.iter().map(|r| *r as f32));
            }
        }
        Matrix::new(docs.len(), n_topics, out)
    }

    /// Each window's similarity to each non-outlier topic, zeroed below the minimum.
    fn window_similarity(&self, sentences: &[String], outliers: usize, opts: &DistributionOptions) -> Result<Vec<Vec<f64>>> {
        let f = self.fitted()?;
        let refs: Vec<&str> = sentences.iter().map(String::as_str).collect();
        let mut sim: Vec<Vec<f64>> = if opts.use_embedding_model {
            let embedder = self
                .stages
                .embedder
                .as_deref()
                .ok_or_else(|| Error::Param("use_embedding_model needs an embedder".to_string()))?;
            let topic_embeddings = f
                .topic_embeddings
                .as_ref()
                .ok_or_else(|| Error::Other("the topics have no embeddings".to_string()))?;
            let windows = embedder.embed(&refs)?;
            let topics: Vec<Vec<f64>> = (outliers..topic_embeddings.rows())
                .map(|r| topic_embeddings.row(r).iter().map(|v| *v as f64).collect())
                .collect();
            windows
                .iter_rows()
                .map(|w| {
                    let w: Vec<f64> = w.iter().map(|v| *v as f64).collect();
                    topics.iter().map(|t| cosine_dense(&w, t)).collect()
                })
                .collect()
        } else {
            let counts = self.stages.vectorizer.transform(&refs)?;
            let weighted = self.stages.weighting.transform(&counts)?;
            let c = &f.c_tf_idf;
            let topic_norms: Vec<f64> = (outliers..c.rows()).map(|r| norm(c.row(r).1)).collect();
            (0..weighted.rows())
                .map(|r| {
                    let (wi, wv) = weighted.row(r);
                    let wn = norm(wv);
                    (outliers..c.rows())
                        .map(|t| cosine_sparse((wi, wv), wn, c.row(t), topic_norms[t - outliers]))
                        .collect()
                })
                .collect()
        };
        for row in &mut sim {
            for s in row.iter_mut() {
                if *s < opts.min_similarity {
                    *s = 0.0;
                }
            }
        }
        Ok(sim)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn opts(window: usize, stride: usize, padding: bool) -> DistributionOptions {
        DistributionOptions { window, stride, padding, ..DistributionOptions::default() }
    }

    #[test]
    fn windows_follow_bertopic() {
        let t = ["a", "b", "c", "d", "e"];
        assert_eq!(token_sets(&t, &opts(3, 1, false)), vec![
            vec!["a", "b", "c"],
            vec!["b", "c", "d"],
            vec!["c", "d", "e"],
        ]);
        // Padding adds ceil(window / stride) - 1 partial windows at the start, and
        // keeps the partial window at the end.
        assert_eq!(token_sets(&t, &opts(3, 2, true)), vec![
            vec!["a"],
            vec!["a", "b", "c"],
            vec!["c", "d", "e"],
            vec!["e"],
        ]);
        // A short document is one window.
        assert_eq!(token_sets(&["x", "y"], &opts(4, 1, false)), vec![vec!["x", "y"]]);
    }
}
