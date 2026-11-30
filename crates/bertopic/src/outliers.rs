//! `reduce_outliers`: give outlier documents (topic `-1`) their nearest topic, by one
//! of BERTopic's strategies. It returns the new topics; apply them with
//! `update_topics`, as BERTopic's users do.

use bertopic_core::{Error, Matrix, Result, Topic, OUTLIER};

use crate::distribution::DistributionOptions;
use crate::model::BERTopic;
use crate::text::{cosine_sparse, norm};

/// How an outlier document is matched to a topic.
pub enum OutlierStrategy<'a> {
    /// The topic with the largest approximate distribution (`"distributions"`).
    Distributions(DistributionOptions),
    /// The topic whose c-TF-IDF row is most similar (`"c-tf-idf"`).
    CTfIdf,
    /// The topic whose embedding is most similar, from these document embeddings
    /// (`"embeddings"`); `None` embeds the outlier documents with the embedder.
    Embeddings(Option<&'a Matrix>),
    /// `"probabilities"`. Not supported yet: it needs each document's probability for
    /// every topic, which `bertopic_core::Clusterer` does not provide.
    Probabilities,
}

impl BERTopic {
    /// Assign each outlier document to its best topic when the best match is at least
    /// `threshold` (for the distribution strategy, that is its minimum similarity).
    /// Documents that match nothing stay outliers. Returns the new topic of each
    /// document; `docs` and `topics` are the documents and their current topics.
    pub fn reduce_outliers(&self, docs: &[&str], topics: &[Topic], strategy: OutlierStrategy<'_>, threshold: f64) -> Result<Vec<Topic>> {
        let f = self.fitted()?;
        if !f.topic_ids.contains(&OUTLIER) {
            return Err(Error::Other("No outliers to reduce.".to_string()));
        }
        if docs.len() != topics.len() {
            return Err(Error::Shape(format!("{} documents for {} topics", docs.len(), topics.len())));
        }
        let outlier_rows: Vec<usize> = (0..topics.len()).filter(|&i| topics[i] == OUTLIER).collect();
        let outlier_docs: Vec<&str> = outlier_rows.iter().map(|&i| docs[i]).collect();
        let non_outlier_ids: Vec<Topic> = f.topic_ids.iter().copied().filter(|t| *t != OUTLIER).collect();

        // The best topic for each outlier document, or `None` if none reaches the threshold.
        let best: Vec<Option<Topic>> = match strategy {
            OutlierStrategy::Distributions(mut opts) => {
                opts.min_similarity = threshold;
                let dist = self.approximate_distribution(&outlier_docs, &opts)?;
                best_by_row(&dist, &non_outlier_ids, 0.0)
            }
            OutlierStrategy::CTfIdf => {
                let counts = self.stages.vectorizer.transform(&outlier_docs)?;
                let weighted = self.stages.weighting.transform(&counts)?;
                let c = &f.c_tf_idf;
                let outliers = f.topic_ids.len() - non_outlier_ids.len();
                let topic_norms: Vec<f64> = (outliers..c.rows()).map(|r| norm(c.row(r).1)).collect();
                let sims: Vec<Vec<f64>> = (0..weighted.rows())
                    .map(|r| {
                        let (wi, wv) = weighted.row(r);
                        let wn = norm(wv);
                        (outliers..c.rows())
                            .map(|t| cosine_sparse((wi, wv), wn, c.row(t), topic_norms[t - outliers]))
                            .collect()
                    })
                    .collect();
                best_by_similarity(&sims, &non_outlier_ids, threshold)
            }
            OutlierStrategy::Embeddings(given) => {
                let owned;
                let emb: &Matrix = match given {
                    Some(e) => {
                        let mut rows = Vec::with_capacity(outlier_rows.len() * e.cols());
                        for &i in &outlier_rows {
                            rows.extend_from_slice(e.row(i));
                        }
                        owned = Matrix::new(outlier_rows.len(), e.cols(), rows)?;
                        &owned
                    }
                    None => {
                        let embedder = self
                            .stages
                            .embedder
                            .as_deref()
                            .ok_or_else(|| Error::Param("the embeddings strategy needs embeddings or an embedder".to_string()))?;
                        owned = embedder.embed(&outlier_docs)?;
                        &owned
                    }
                };
                let t = f
                    .topic_embeddings
                    .as_ref()
                    .ok_or_else(|| Error::Other("the topics have no embeddings".to_string()))?;
                let outliers = f.topic_ids.len() - non_outlier_ids.len();
                let sims: Vec<Vec<f64>> = emb
                    .iter_rows()
                    .map(|e| {
                        (outliers..t.rows())
                            .map(|r| cosine_f64(e, t.row(r)))
                            .collect()
                    })
                    .collect();
                best_by_similarity(&sims, &non_outlier_ids, threshold)
            }
            OutlierStrategy::Probabilities => {
                return Err(Error::Param(
                    "the probabilities strategy needs per-topic probabilities, which bertopic_core::Clusterer does not provide yet"
                        .to_string(),
                ));
            }
        };

        let mut next = best.into_iter();
        Ok(topics
            .iter()
            .map(|&t| {
                if t == OUTLIER {
                    next.next().flatten().unwrap_or(OUTLIER)
                } else {
                    t
                }
            })
            .collect())
    }
}

/// Each row's largest entry as a topic, when the row sums above `floor`.
fn best_by_row(m: &Matrix, ids: &[Topic], floor: f32) -> Vec<Option<Topic>> {
    m.iter_rows()
        .map(|row| {
            let sum: f32 = row.iter().sum();
            if sum > floor { argmax(row.iter().map(|v| *v as f64)).map(|p| ids[p]) } else { None }
        })
        .collect()
}

/// Each row's most similar topic, zeroing similarities below `threshold` first.
fn best_by_similarity(sims: &[Vec<f64>], ids: &[Topic], threshold: f64) -> Vec<Option<Topic>> {
    sims.iter()
        .map(|row| {
            let kept: Vec<f64> = row.iter().map(|s| if *s < threshold { 0.0 } else { *s }).collect();
            let sum: f64 = kept.iter().sum();
            if sum > 0.0 { argmax(kept.into_iter()).map(|p| ids[p]) } else { None }
        })
        .collect()
}

/// The position of the first largest value (`np.argmax`).
fn argmax(values: impl Iterator<Item = f64>) -> Option<usize> {
    let mut best: Option<(usize, f64)> = None;
    for (i, v) in values.enumerate() {
        match best {
            Some((_, b)) if v <= b => {}
            _ => best = Some((i, v)),
        }
    }
    best.map(|(i, _)| i)
}

fn cosine_f64(a: &[f32], b: &[f32]) -> f64 {
    let a: Vec<f64> = a.iter().map(|v| *v as f64).collect();
    let b: Vec<f64> = b.iter().map(|v| *v as f64).collect();
    crate::text::cosine_dense(&a, &b)
}
