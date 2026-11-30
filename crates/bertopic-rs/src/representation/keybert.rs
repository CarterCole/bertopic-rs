//! KeyBERTInspired: topic words chosen by similarity to the topic's representative
//! documents, following BERTopic 0.17.4's `representation/_keybert.py`.
//!
//! 1. Representative documents per topic, drawn and ranked as in [`crate::representation::docs`].
//! 2. Candidate words per topic: the top `nr_candidate_words` terms of the topic's
//!    c-TF-IDF row.
//! 3. The topic's embedding is the mean of its representative documents' embeddings.
//! 4. Each candidate word's cosine similarity to that embedding; the top `top_n_words`
//!    per topic are returned with their similarities, best first.
//!
//! Two behaviours of BERTopic are reproduced on purpose:
//!
//! - With precomputed document embeddings, BERTopic 0.17.4 indexes `embeddings` by each
//!   representative document's position in the flat list of representative documents,
//!   not by its document index. So the topic embeddings are means of the rows at those
//!   positions. Without precomputed embeddings it embeds the representative documents,
//!   which is the path BERTopic takes when KeyBERTInspired is one of several aspects.
//! - `random_state` is stored but unused: the sample is drawn with a fixed seed (see
//!   [`crate::representation::docs::SAMPLE_SEED`]), as in BERTopic.
//!
//! Candidate selection at ties is the one place this port cannot match BERTopic exactly
//! from a sorted [`Csr`](crate::Csr): BERTopic takes the top `nr_candidate_words` with NumPy's
//! `argpartition`, whose choice among words tied at the cut depends on its internal
//! order. [`KeyBertInspired::candidate_words`] breaks ties by column. The
//! [`KeyBertInspired::extract_with_candidates`] entry point takes candidate words as
//! given, which is how the parity tests isolate everything else.

use std::collections::{BTreeMap, HashMap};

use crate::{Error, Matrix, Representation, Result, Topic, TopicContext, TopicWords};

use crate::representation::docs::{check_context, representative_docs};
use crate::representation::mmr::cosine;

/// KeyBERT-like topic words, with BERTopic's parameter names and defaults.
#[derive(Clone, Debug, PartialEq)]
pub struct KeyBertInspired {
    /// The number of words to keep per topic.
    pub top_n_words: usize,
    /// The number of representative documents per topic.
    pub nr_repr_docs: usize,
    /// The number of documents drawn per topic before removing duplicates.
    pub nr_samples: usize,
    /// The number of c-TF-IDF candidate words per topic.
    pub nr_candidate_words: usize,
    /// Stored for parity with BERTopic; BERTopic 0.17.4 does not use it.
    pub random_state: u64,
}

impl Default for KeyBertInspired {
    fn default() -> Self {
        KeyBertInspired { top_n_words: 10, nr_repr_docs: 5, nr_samples: 500, nr_candidate_words: 100, random_state: 42 }
    }
}

impl KeyBertInspired {
    /// The candidate words of each topic: the top `nr_candidate_words` terms of its
    /// c-TF-IDF row, best first. A topic with fewer non-zero terms is padded with empty
    /// words, as BERTopic pads it. Ties at the cut go to the lower column index.
    pub fn candidate_words(&self, ctx: &TopicContext<'_>) -> Result<BTreeMap<Topic, Vec<String>>> {
        check_context(ctx)?;
        let mut out = BTreeMap::new();
        for (row, &topic) in ctx.topic_ids.iter().enumerate() {
            let (columns, values) = ctx.c_tf_idf.row(row);
            let mut ranked: Vec<(usize, f64)> = columns.iter().zip(values).map(|(&c, &v)| (c, v)).filter(|&(_, v)| v > 0.0).collect();
            ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            let mut words: Vec<String> =
                ranked.iter().take(self.nr_candidate_words).map(|&(c, _)| ctx.vocabulary[c].clone()).collect();
            words.resize(self.nr_candidate_words, String::new());
            out.insert(topic, words);
        }
        Ok(out)
    }

    /// The topic words with candidate words chosen by [`Self::candidate_words`].
    pub fn refine(&self, ctx: &TopicContext<'_>) -> Result<TopicWords> {
        let candidates = self.candidate_words(ctx)?;
        self.extract_with_candidates(ctx, &candidates)
    }

    /// The topic words, with the candidate words for each topic given. `candidates` must
    /// have an entry for every topic in `ctx.topic_ids`.
    pub fn extract_with_candidates(
        &self,
        ctx: &TopicContext<'_>,
        candidates: &BTreeMap<Topic, Vec<String>>,
    ) -> Result<TopicWords> {
        let embedder = ctx.embedder.ok_or_else(|| Error::Param("KeyBERTInspired needs an embedding model in the context".into()))?;
        let repr = representative_docs(ctx, self.nr_samples, self.nr_repr_docs)?;

        // Flat list of representative documents, topic by topic, as BERTopic builds it.
        let counts: Vec<usize> = repr.documents.iter().map(Vec::len).collect();
        let flat_docs: Vec<&str> = repr.documents.iter().flatten().map(|&doc| ctx.docs[doc]).collect();
        let repr_embeddings: Matrix = match ctx.doc_embeddings {
            Some(doc_embeddings) => {
                // BERTopic indexes the precomputed embeddings by flat position (see module docs).
                if flat_docs.len() > doc_embeddings.rows() {
                    return Err(Error::Shape(format!(
                        "{} representative positions but {} document embeddings",
                        flat_docs.len(),
                        doc_embeddings.rows()
                    )));
                }
                let positions: Vec<usize> = (0..flat_docs.len()).collect();
                doc_embeddings.select_rows(&positions)
            }
            None => embedder.embed(&flat_docs)?,
        };
        let topic_embeddings = mean_rows(&repr_embeddings, &counts)?;

        // Each candidate word, once, in first-appearance order, embedded once.
        let mut vocab: Vec<&str> = Vec::new();
        let mut vocab_position: HashMap<&str, usize> = HashMap::new();
        let mut topic_candidates: Vec<Vec<usize>> = Vec::with_capacity(ctx.topic_ids.len());
        for topic in ctx.topic_ids {
            let words = candidates.get(topic).ok_or_else(|| Error::Param(format!("no candidate words for topic {topic}")))?;
            let positions = words
                .iter()
                .map(|word| {
                    *vocab_position.entry(word.as_str()).or_insert_with(|| {
                        vocab.push(word.as_str());
                        vocab.len() - 1
                    })
                })
                .collect();
            topic_candidates.push(positions);
        }
        let word_embeddings = embedder.embed(&vocab)?;

        let mut out = TopicWords::new();
        for (row, &topic) in ctx.topic_ids.iter().enumerate() {
            let words = &candidates[&topic];
            let mut ranked: Vec<(usize, f64)> = topic_candidates[row]
                .iter()
                .enumerate()
                .map(|(i, &pos)| (i, cosine(topic_embeddings.row(row), word_embeddings.row(pos))))
                .collect();
            ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            let top: Vec<(String, f32)> = ranked
                .into_iter()
                .take(self.top_n_words)
                .map(|(i, similarity)| (words[i].clone(), similarity as f32))
                .collect();
            out.insert(topic, top);
        }
        Ok(out)
    }
}

impl Representation for KeyBertInspired {
    fn extract(&self, ctx: &TopicContext<'_>, _current: &TopicWords) -> Result<TopicWords> {
        self.refine(ctx)
    }
}

/// The mean of each consecutive run of `counts[k]` rows, as an f32 matrix with one row per run.
fn mean_rows(rows: &Matrix, counts: &[usize]) -> Result<Matrix> {
    let cols = rows.cols();
    let mut data = Vec::with_capacity(counts.len() * cols);
    let mut start = 0;
    for &count in counts {
        let mut sum = vec![0f64; cols];
        for r in start..start + count {
            for (s, &v) in sum.iter_mut().zip(rows.row(r)) {
                *s += f64::from(v);
            }
        }
        data.extend(sum.iter().map(|s| (s / count as f64) as f32));
        start += count;
    }
    Matrix::new(counts.len(), cols, data)
}
