//! Representative documents per topic, as BERTopic's `_extract_representative_docs` finds
//! them.
//!
//! For each topic BERTopic draws `nr_samples` of its documents with replacement, keeps
//! the unique ones, and ranks them by the cosine similarity between each document's
//! class-based TF-IDF vector and the topic's c-TF-IDF row.
//!
//! `TopicContext` carries the documents and the c-TF-IDF matrix, but not the fitted
//! vectorizer or weighting that BERTopic uses to weight one document. So this module
//! rebuilds them from what the context has: word counts over the context's vocabulary
//! with scikit-learn's default tokenisation, and the idf of the default
//! `ClassTfidfTransformer`, which it recovers from the per-topic counts. The rebuilt
//! weights are checked against the context's c-TF-IDF matrix, and a mismatch (BM25
//! weighting, `reduce_frequent_words`, seed words, a different tokeniser) is an error
//! rather than a silent difference.

use std::collections::{BTreeMap, HashMap, HashSet};

use crate::{Csr, Error, Result, Topic, TopicContext};

use crate::rng::{Mt19937, choice_with_replacement};

/// The seed of the sample in BERTopic's `_extract_representative_docs`, a literal there.
/// KeyBERTInspired's own `random_state` is never passed on, so it does not change the draw.
pub const SAMPLE_SEED: u32 = 42;

/// Representative documents for each topic.
#[derive(Clone, Debug, PartialEq)]
pub struct RepresentativeDocs {
    /// The topics, in the order of `TopicContext::topic_ids`.
    pub topic_ids: Vec<Topic>,
    /// Per topic, the indices of its most representative documents, most similar first.
    pub documents: Vec<Vec<usize>>,
    /// Per topic, the unique documents drawn in the sample, in order of first draw.
    pub sampled: Vec<Vec<usize>>,
}

/// BERTopic's `_extract_representative_docs` for every topic in `ctx`: draw `nr_samples`
/// documents per topic with the seed BERTopic uses, keep the unique ones, and return the
/// `nr_repr_docs` most similar to the topic's c-TF-IDF row (fewer if the topic has fewer
/// unique draws).
pub fn representative_docs(ctx: &TopicContext<'_>, nr_samples: usize, nr_repr_docs: usize) -> Result<RepresentativeDocs> {
    check_context(ctx)?;
    if nr_samples == 0 || nr_repr_docs == 0 {
        return Err(Error::Param("nr_samples and nr_repr_docs must both be at least 1".into()));
    }
    let members = topic_members(ctx)?;
    let mut rng = Mt19937::new(SAMPLE_SEED);
    let mut sampled = Vec::with_capacity(members.len());
    for group in &members {
        let draws = choice_with_replacement(&mut rng, group.len(), nr_samples)?;
        let mut seen = HashSet::new();
        let unique: Vec<usize> = draws.into_iter().map(|d| group[d]).filter(|&doc| seen.insert(doc)).collect();
        sampled.push(unique);
    }

    let weights = match ctx.doc_weights {
        Some(given) => DocumentWeights::given(ctx, given)?,
        None => DocumentWeights::rebuild(ctx)?,
    };
    let mut documents = Vec::with_capacity(sampled.len());
    for (row, unique) in sampled.iter().enumerate() {
        let mut ranked: Vec<(f64, usize)> = unique.iter().map(|&doc| (weights.similarity(doc, ctx.c_tf_idf, row), doc)).collect();
        ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        documents.push(ranked.into_iter().take(nr_repr_docs).map(|(_, doc)| doc).collect());
    }
    Ok(RepresentativeDocs { topic_ids: ctx.topic_ids.to_vec(), documents, sampled })
}

/// Words of a document as scikit-learn's default `CountVectorizer` splits them: the
/// lowercased runs of two or more word characters (`(?u)\b\w\w+\b`). Rust's
/// `is_alphanumeric` stands in for Python's `\w`, which differs on some combining marks.
/// A different split changes the counts, so the check in [`DocumentWeights::rebuild`]
/// reports it instead of ranking with the wrong weights.
pub(crate) fn tokens(doc: &str) -> Vec<String> {
    doc.to_lowercase()
        .split(|c: char| !(c.is_alphanumeric() || c == '_'))
        .filter(|word| word.chars().count() >= 2)
        .map(str::to_owned)
        .collect()
}

/// Checks that the context's parts agree in size and that its topics are ascending.
pub(crate) fn check_context(ctx: &TopicContext<'_>) -> Result<()> {
    if ctx.docs.len() != ctx.doc_topics.len() {
        return Err(Error::Shape(format!("{} documents but {} topic labels", ctx.docs.len(), ctx.doc_topics.len())));
    }
    if ctx.c_tf_idf.rows() != ctx.topic_ids.len() || ctx.c_tf_idf.cols() != ctx.vocabulary.len() {
        return Err(Error::Shape(format!(
            "c-TF-IDF is {}x{} for {} topics and {} words",
            ctx.c_tf_idf.rows(),
            ctx.c_tf_idf.cols(),
            ctx.topic_ids.len(),
            ctx.vocabulary.len()
        )));
    }
    if ctx.topic_ids.windows(2).any(|w| w[0] >= w[1]) {
        return Err(Error::Param("topic_ids must be strictly ascending".into()));
    }
    Ok(())
}

/// The documents of each topic, in `topic_ids` order, each group in document order.
fn topic_members(ctx: &TopicContext<'_>) -> Result<Vec<Vec<usize>>> {
    let mut members = vec![Vec::new(); ctx.topic_ids.len()];
    let position: HashMap<Topic, usize> = ctx.topic_ids.iter().enumerate().map(|(i, &t)| (t, i)).collect();
    for (doc, topic) in ctx.doc_topics.iter().enumerate() {
        let row = position.get(topic).ok_or_else(|| Error::Param(format!("document {doc} has topic {topic}, which is not in topic_ids")))?;
        members[*row].push(doc);
    }
    if let Some(row) = members.iter().position(Vec::is_empty) {
        return Err(Error::Param(format!("topic {} has no documents", ctx.topic_ids[row])));
    }
    Ok(members)
}

/// Each document's weights over the vocabulary: as (vocabulary index, weight) pairs in
/// ascending index order, either given by the pipeline (`TopicContext::doc_weights`) or
/// rebuilt as count times the idf of the default c-TF-IDF weighting. Cosine
/// similarity ignores each document's scale, so the two rank documents alike.
struct DocumentWeights {
    weights: Vec<Vec<(usize, f64)>>,
}

impl DocumentWeights {
    /// The pipeline's own per-document weights.
    fn given(ctx: &TopicContext<'_>, given: &Csr) -> Result<DocumentWeights> {
        if given.rows() != ctx.docs.len() || given.cols() != ctx.vocabulary.len() {
            return Err(Error::Shape(format!(
                "doc_weights is {}x{} for {} documents and {} words",
                given.rows(),
                given.cols(),
                ctx.docs.len(),
                ctx.vocabulary.len()
            )));
        }
        let weights = (0..given.rows())
            .map(|i| {
                let (idx, val) = given.row(i);
                idx.iter().copied().zip(val.iter().copied()).collect()
            })
            .collect();
        Ok(DocumentWeights { weights })
    }

    /// Count every document's words, recover the idf from the per-topic counts, and check
    /// that the result reproduces `ctx.c_tf_idf` (weights are `count / row total * idf`).
    fn rebuild(ctx: &TopicContext<'_>) -> Result<DocumentWeights> {
        let index: HashMap<&str, usize> = ctx.vocabulary.iter().enumerate().map(|(i, w)| (w.as_str(), i)).collect();
        let counts: Vec<Vec<(usize, f64)>> = ctx.docs.iter().map(|doc| count_terms(doc, &index)).collect();

        let position: HashMap<Topic, usize> = ctx.topic_ids.iter().enumerate().map(|(i, &t)| (t, i)).collect();
        let mut topic_counts: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); ctx.topic_ids.len()];
        for (doc, row_counts) in counts.iter().enumerate() {
            let row = *position
                .get(&ctx.doc_topics[doc])
                .ok_or_else(|| Error::Param(format!("document {doc} has topic {}, which is not in topic_ids", ctx.doc_topics[doc])))?;
            for &(word, count) in row_counts {
                *topic_counts[row].entry(word).or_insert(0.0) += count;
            }
        }
        let idf = class_idf(&topic_counts, ctx.vocabulary.len());
        check_against_c_tf_idf(&topic_counts, &idf, ctx.c_tf_idf)?;
        let weights = counts.into_iter().map(|row| row.into_iter().map(|(w, c)| (w, c * idf[w])).collect()).collect();
        Ok(DocumentWeights { weights })
    }

    /// Cosine similarity between a document's weights and a topic's c-TF-IDF row.
    fn similarity(&self, doc: usize, c_tf_idf: &Csr, row: usize) -> f64 {
        let (doc_norm_sq, dot) = self.weights[doc]
            .iter()
            .fold((0f64, 0f64), |(norm, dot), &(word, weight)| (norm + weight * weight, dot + weight * c_tf_idf.get(row, word)));
        let (_, values) = c_tf_idf.row(row);
        let topic_norm_sq: f64 = values.iter().map(|v| v * v).sum();
        if doc_norm_sq == 0.0 || topic_norm_sq == 0.0 {
            0.0
        } else {
            dot / (doc_norm_sq.sqrt() * topic_norm_sq.sqrt())
        }
    }
}

fn count_terms(doc: &str, index: &HashMap<&str, usize>) -> Vec<(usize, f64)> {
    let mut counts: BTreeMap<usize, f64> = BTreeMap::new();
    for token in tokens(doc) {
        if let Some(&word) = index.get(token.as_str()) {
            *counts.entry(word).or_insert(0.0) += 1.0;
        }
    }
    counts.into_iter().collect()
}

/// BERTopic's `ClassTfidfTransformer.fit` idf: `log(avg / df + 1)`, where `df` is each
/// word's total count over the topics and `avg` is the truncated mean topic length.
fn class_idf(topic_counts: &[BTreeMap<usize, f64>], vocab: usize) -> Vec<f64> {
    let row_sums: Vec<f64> = topic_counts.iter().map(|row| row.values().sum()).collect();
    let avg = (row_sums.iter().sum::<f64>() / row_sums.len() as f64).trunc();
    let mut df = vec![0f64; vocab];
    for row in topic_counts {
        for (&word, &count) in row {
            df[word] += count;
        }
    }
    df.iter().map(|&d| (avg / d + 1.0).ln()).collect()
}

/// Checks that `count / row total * idf` reproduces the c-TF-IDF row of each topic, and
/// that the row has no other non-zero words.
fn check_against_c_tf_idf(topic_counts: &[BTreeMap<usize, f64>], idf: &[f64], c_tf_idf: &Csr) -> Result<()> {
    for (row, counts) in topic_counts.iter().enumerate() {
        let total: f64 = counts.values().sum();
        if c_tf_idf.row(row).0.len() != counts.len() {
            return Err(not_default_weighting(format!("topic row {row} has a different set of words")));
        }
        for (&word, &count) in counts {
            let expected = count / total * idf[word];
            let actual = c_tf_idf.get(row, word);
            if (expected - actual).abs() > 1e-9 * expected.abs().max(actual.abs()) + 1e-15 {
                return Err(not_default_weighting(format!("topic row {row}, word {word}: {actual} where {expected} is expected")));
            }
        }
    }
    Ok(())
}

fn not_default_weighting(detail: String) -> Error {
    Error::Param(format!(
        "c_tf_idf is not the default class-based TF-IDF of these documents ({detail}); \
         KeyBERTInspired cannot rebuild the per-document weights for this weighting"
    ))
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use crate::test_support::load_fixture;
    use crate::{Csr, Topic};

    use super::{count_terms, tokens};

    #[test]
    fn given_doc_weights_rank_like_the_rebuilt_ones() {
        let p: serde_json::Value = load_fixture("shared/pipeline.json").unwrap();
        let docs: Vec<String> = serde_json::from_value(p["docs"].clone()).unwrap();
        let refs: Vec<&str> = docs.iter().map(String::as_str).collect();
        let doc_topics: Vec<Topic> = serde_json::from_value(p["topics"].clone()).unwrap();
        let topic_ids: Vec<Topic> = serde_json::from_value(p["topic_ids"].clone()).unwrap();
        let c: Csr = serde_json::from_value(p["c_tf_idf"].clone()).unwrap();
        let vocab: Vec<String> = serde_json::from_value(p["vocabulary"].clone()).unwrap();
        let mut ctx = crate::TopicContext {
            docs: &refs,
            doc_topics: &doc_topics,
            topic_ids: &topic_ids,
            c_tf_idf: &c,
            vocabulary: &vocab,
            doc_weights: None,
            embedder: None,
            doc_embeddings: None,
        };
        let rebuilt = super::representative_docs(&ctx, 500, 5).unwrap();
        // Scale each document's weights differently: cosine similarity must not care,
        // as with ClassTfidf's normalised rows.
        let w = super::DocumentWeights::rebuild(&ctx).unwrap();
        let dense: Vec<Vec<f64>> = w
            .weights
            .iter()
            .enumerate()
            .map(|(i, row)| {
                let mut d = vec![0.0; vocab.len()];
                row.iter().for_each(|&(j, v)| d[j] = v * (1.0 + i as f64));
                d
            })
            .collect();
        let given = Csr::from_dense(&dense, vocab.len()).unwrap();
        ctx.doc_weights = Some(&given);
        let from_given = super::representative_docs(&ctx, 500, 5).unwrap();
        assert_eq!(rebuilt.documents, from_given.documents);
        assert_eq!(rebuilt.sampled, from_given.sampled);
    }

    #[test]
    fn tokens_are_lowercase_word_runs_of_two_or_more() {
        assert_eq!(tokens("The cat, a dog's bed_1 -- X!"), vec!["the", "cat", "dog", "bed_1"]);
        assert_eq!(tokens("Ünïcode words ok"), vec!["ünïcode", "words", "ok"]);
    }

    #[test]
    fn word_counts_match_countvectorizer_on_the_pipeline() {
        let p: serde_json::Value = load_fixture("shared/pipeline.json").unwrap();
        let vocab: Vec<String> = serde_json::from_value(p["vocabulary"].clone()).unwrap();
        let docs: Vec<String> = serde_json::from_value(p["docs"].clone()).unwrap();
        let doc_topics: Vec<Topic> = serde_json::from_value(p["topics"].clone()).unwrap();
        let topic_ids: Vec<Topic> = serde_json::from_value(p["topic_ids"].clone()).unwrap();
        let expected: Csr = serde_json::from_value(p["counts_per_topic"].clone()).unwrap();

        let index: HashMap<&str, usize> = vocab.iter().enumerate().map(|(i, w)| (w.as_str(), i)).collect();
        let mut got = vec![vec![0f64; vocab.len()]; topic_ids.len()];
        for (doc, text) in docs.iter().enumerate() {
            let row = topic_ids.iter().position(|&t| t == doc_topics[doc]).unwrap();
            for (word, count) in count_terms(text, &index) {
                got[row][word] += count;
            }
        }
        for (row, counts) in got.iter().enumerate() {
            for (word, &count) in counts.iter().enumerate() {
                assert_eq!(count, expected.get(row, word), "topic row {row}, word {}", vocab[word]);
            }
        }
    }
}
