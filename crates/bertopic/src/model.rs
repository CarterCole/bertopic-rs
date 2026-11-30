//! The `BERTopic` pipeline, following `bertopic/_bertopic.py`: `fit_transform`,
//! `transform`, the topic and document accessors, topic reduction, and
//! `update_topics`. Distributions and outlier reduction live in their own modules.

use std::collections::BTreeMap;

use bertopic_core::{
    Clusterer, Csr, Embedder, Error, Matrix, Reducer, Representation, Result, Topic, TopicContext, TopicWords,
    Vectorizer, Weighting, OUTLIER,
};

use crate::linkage::{average_linkage, square};
use crate::rng::sample_by_topic;
use crate::text::{cosine_dense, cosine_sparse, norm, preprocess, sparse_cosine_distances, top_words};

/// How many topics to end with: a count, or `Auto`, which merges topics by running
/// HDBSCAN on their embeddings (BERTopic's `nr_topics="auto"`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NrTopics {
    /// Merge down to this many topics, the outlier topic included.
    Fixed(usize),
    /// Merge with HDBSCAN on the topic vectors, as BERTopic's `"auto"`.
    Auto,
}

/// BERTopic's scalar parameters. The stages are in [`Stages`].
#[derive(Clone, Debug, PartialEq)]
pub struct Params {
    /// Words kept per topic (`top_n_words`).
    pub top_n_words: usize,
    /// Smallest topic the default clusterer should find (`min_topic_size`). The
    /// clusterer is built by the caller, so this is kept for it to read.
    pub min_topic_size: usize,
    /// `nr_topics`: `None` keeps every topic the clusterer finds.
    pub nr_topics: Option<NrTopics>,
    /// `calculate_probabilities`. Not supported yet: it needs per-topic membership
    /// vectors, which `bertopic_core::Clusterer` does not provide.
    pub calculate_probabilities: bool,
    /// `language`. Used only without an embedder, as in BERTopic, where it decides
    /// whether document text is reduced to ASCII letters and digits.
    pub language: String,
}

impl Default for Params {
    fn default() -> Params {
        Params {
            top_n_words: 10,
            min_topic_size: 10,
            nr_topics: None,
            calculate_probabilities: false,
            language: "english".to_string(),
        }
    }
}

/// BERTopic's `representation_model`: a chain for the main topic words, and named
/// aspects, each with its own chain. An empty chain keeps the c-TF-IDF words, cut to
/// `top_n_words`.
#[derive(Default)]
pub struct RepresentationModel {
    /// The chain for the main words, applied in order. Empty for the c-TF-IDF words.
    pub main: Vec<Box<dyn Representation>>,
    /// Named aspects (BERTopic's `representation_model={...}` entries other than
    /// `"Main"`), each with its own chain, in the order given.
    pub aspects: Vec<(String, Vec<Box<dyn Representation>>)>,
}

/// The stage objects, one per BERTopic step.
pub struct Stages {
    /// Embeds documents when no embeddings are given, and words for `find_topics`.
    pub embedder: Option<Box<dyn Embedder>>,
    /// Reduces the embeddings (UMAP by default).
    pub reducer: Box<dyn Reducer>,
    /// Clusters the reduced embeddings (HDBSCAN by default).
    pub clusterer: Box<dyn Clusterer>,
    /// Counts the words of each topic's documents (CountVectorizer by default).
    pub vectorizer: Box<dyn Vectorizer>,
    /// Weights the counts into c-TF-IDF (ClassTfidfTransformer by default).
    pub weighting: Box<dyn Weighting>,
    /// The HDBSCAN (`min_cluster_size = 2`) that `NrTopics::Auto` runs on topic
    /// embeddings.
    pub reduction_clusterer: Option<Box<dyn Clusterer>>,
    /// The representation chains that refine the topic words.
    pub representation: RepresentationModel,
}

/// Everything a fitted model holds. Rows of `c_tf_idf` and `topic_embeddings` follow
/// `topic_ids`.
pub(crate) struct Fitted {
    pub(crate) topics: Vec<Topic>,
    pub(crate) probabilities: Option<Vec<f32>>,
    pub(crate) topic_ids: Vec<Topic>,
    pub(crate) c_tf_idf: Csr,
    pub(crate) topic_words: TopicWords,
    pub(crate) aspects: Vec<(String, TopicWords)>,
    pub(crate) topic_embeddings: Option<Matrix>,
    pub(crate) representative_docs: BTreeMap<Topic, Vec<String>>,
    /// `TopicMapper`: each topic the clusterer first found, mapped to its current id.
    pub(crate) mapping: BTreeMap<Topic, Topic>,
}

/// A topic's row in [`BERTopic::get_topic_info`] (the columns of BERTopic's table).
#[derive(Clone, Debug, PartialEq)]
pub struct TopicInfo {
    /// The topic id; `-1` is the outlier topic.
    pub topic: Topic,
    /// The number of documents in the topic.
    pub count: usize,
    /// `{topic}_{word}_{word}_{word}_{word}` from the first four main words.
    pub name: String,
    /// The main words, best first.
    pub representation: Vec<String>,
    /// Each aspect's words, in the order the aspects were configured.
    pub aspects: Vec<(String, Vec<String>)>,
    /// The topic's representative documents, best first.
    pub representative_docs: Vec<String>,
}

/// A document's row in [`BERTopic::get_document_info`].
#[derive(Clone, Debug, PartialEq)]
pub struct DocumentInfo {
    /// The document's text.
    pub document: String,
    /// The document's topic.
    pub topic: Topic,
    /// The topic's name (see [`TopicInfo::name`]).
    pub name: String,
    /// The topic's main words joined with ` - `.
    pub top_n_words: String,
    /// The probability of the assigned topic, when the clusterer gives one.
    pub probability: Option<f32>,
    /// Whether the document is one of its topic's representative documents.
    pub representative: bool,
}

/// BERTopic: the fitted topics, and the stages that made them.
pub struct BERTopic {
    pub(crate) params: Params,
    pub(crate) stages: Stages,
    pub(crate) fitted: Option<Fitted>,
}

/// How a topic's embeddings are computed after its documents are re-labelled.
pub(crate) enum Vectors<'a> {
    /// The mean of these document embeddings in each topic (fitting).
    Docs(&'a Matrix),
    /// The size-weighted mean of the embeddings of the topics that were merged.
    Merged(Merge),
    /// The mean of the word embeddings of each topic, weighted by c-TF-IDF (when
    /// there is an embedder).
    Keywords,
    /// Leave the topic embeddings as they are.
    Keep,
}

/// The topic merge behind a reduction: each old topic's embedding, size and new id.
pub(crate) struct Merge {
    pub(crate) old_ids: Vec<Topic>,
    pub(crate) old: Matrix,
    pub(crate) sizes: BTreeMap<Topic, usize>,
    pub(crate) to: BTreeMap<Topic, Topic>,
}

/// What one extraction of topic words produced.
pub(crate) struct Extracted {
    pub(crate) topic_ids: Vec<Topic>,
    pub(crate) c_tf_idf: Csr,
    pub(crate) main: TopicWords,
    /// `None` leaves the aspects as they were.
    pub(crate) aspects: Option<Vec<(String, TopicWords)>>,
    /// `None` leaves the topic embeddings as they were.
    pub(crate) embeddings: Option<Matrix>,
}

/// Settings for [`BERTopic::update_topics`], which take BERTopic's arguments.
pub struct UpdateOptions {
    /// Words kept per topic.
    pub top_n_words: usize,
    /// A new vectorizer, or `None` to refit the current one.
    pub vectorizer: Option<Box<dyn Vectorizer>>,
    /// A new c-TF-IDF weighting, or `None` to refit the current one.
    pub weighting: Option<Box<dyn Weighting>>,
    /// The representation to use from now on (BERTopic resets it to the default).
    pub representation: RepresentationModel,
}

impl Default for UpdateOptions {
    fn default() -> UpdateOptions {
        UpdateOptions {
            top_n_words: 10,
            vectorizer: None,
            weighting: None,
            representation: RepresentationModel::default(),
        }
    }
}

impl BERTopic {
    /// A model with these stages and parameters, not yet fitted.
    pub fn new(stages: Stages, params: Params) -> BERTopic {
        BERTopic { params, stages, fitted: None }
    }

    /// The scalar parameters.
    pub fn params(&self) -> &Params {
        &self.params
    }

    /// Whether the model has been fitted.
    pub fn is_fitted(&self) -> bool {
        self.fitted.is_some()
    }

    pub(crate) fn fitted(&self) -> Result<&Fitted> {
        self.fitted.as_ref().ok_or(Error::NotFitted("BERTopic"))
    }

    /// The topic of each document, as fitted or as last changed.
    pub fn topics(&self) -> Result<&[Topic]> {
        Ok(&self.fitted()?.topics)
    }

    /// The probability of each document's topic, when the clusterer gives one.
    pub fn probabilities(&self) -> Result<Option<&[f32]>> {
        Ok(self.fitted()?.probabilities.as_deref())
    }

    /// The topic ids with a c-TF-IDF row, ascending (the outlier topic first).
    pub fn topic_ids(&self) -> Result<&[Topic]> {
        Ok(&self.fitted()?.topic_ids)
    }

    /// The c-TF-IDF matrix: one row per entry of [`topic_ids`](Self::topic_ids), one
    /// column per vocabulary word.
    pub fn c_tf_idf(&self) -> Result<&Csr> {
        Ok(&self.fitted()?.c_tf_idf)
    }

    /// Each topic's embedding, one row per entry of [`topic_ids`](Self::topic_ids).
    pub fn topic_embeddings(&self) -> Result<Option<&Matrix>> {
        Ok(self.fitted()?.topic_embeddings.as_ref())
    }

    /// Documents per topic.
    pub fn topic_sizes(&self) -> Result<BTreeMap<Topic, usize>> {
        Ok(sizes_in_order(&self.fitted()?.topics).into_iter().collect())
    }

    /// A topic's main words and scores, or `None` for an unknown topic
    /// (BERTopic's `get_topic`).
    pub fn get_topic(&self, topic: Topic) -> Result<Option<&[(String, f32)]>> {
        Ok(self.fitted()?.topic_words.get(&topic).map(Vec::as_slice))
    }

    /// Every topic's main words (BERTopic's `get_topics`).
    pub fn get_topics(&self) -> Result<&TopicWords> {
        Ok(&self.fitted()?.topic_words)
    }

    /// One row per topic, by topic id (BERTopic's `get_topic_info`).
    pub fn get_topic_info(&self) -> Result<Vec<TopicInfo>> {
        let f = self.fitted()?;
        let sizes: BTreeMap<Topic, usize> = sizes_in_order(&f.topics).into_iter().collect();
        Ok(sizes
            .into_iter()
            .map(|(topic, count)| {
                let words = f.topic_words.get(&topic);
                TopicInfo {
                    topic,
                    count,
                    name: topic_name(topic, words),
                    representation: words.map(|w| w.iter().map(|(s, _)| s.clone()).collect()).unwrap_or_default(),
                    aspects: f
                        .aspects
                        .iter()
                        .map(|(name, a)| (name.clone(), a.get(&topic).map(|w| words_of(w)).unwrap_or_default()))
                        .collect(),
                    representative_docs: f.representative_docs.get(&topic).cloned().unwrap_or_default(),
                }
            })
            .collect())
    }

    /// One row per document: its topic, name, words, probability, and whether it is a
    /// representative document (BERTopic's `get_document_info`). `docs` are the
    /// documents the model was fitted on.
    pub fn get_document_info(&self, docs: &[&str]) -> Result<Vec<DocumentInfo>> {
        let f = self.fitted()?;
        check_len("documents", docs.len(), f.topics.len())?;
        Ok(docs
            .iter()
            .enumerate()
            .map(|(i, doc)| {
                let topic = f.topics[i];
                let words = f.topic_words.get(&topic);
                DocumentInfo {
                    document: doc.to_string(),
                    topic,
                    name: topic_name(topic, words),
                    top_n_words: words
                        .map(|w| w.iter().map(|(s, _)| s.as_str()).collect::<Vec<_>>().join(" - "))
                        .unwrap_or_default(),
                    probability: f.probabilities.as_ref().map(|p| p[i]),
                    representative: f
                        .representative_docs
                        .values()
                        .any(|docs| docs.iter().any(|d| d.as_str() == *doc)),
                }
            })
            .collect())
    }

    /// The representative documents of one topic, or of every topic when `topic` is
    /// `None` (BERTopic's `get_representative_docs`).
    pub fn get_representative_docs(&self, topic: Option<Topic>) -> Result<Option<Vec<String>>> {
        let f = self.fitted()?;
        Ok(match topic {
            Some(t) => f.representative_docs.get(&t).cloned(),
            None => Some(f.representative_docs.values().flatten().cloned().collect()),
        })
    }

    /// Every topic's representative documents, by topic.
    pub fn representative_docs(&self) -> Result<&BTreeMap<Topic, Vec<String>>> {
        Ok(&self.fitted()?.representative_docs)
    }

    fn check_supported(&self) -> Result<()> {
        if self.params.calculate_probabilities {
            return Err(Error::Param(
                "calculate_probabilities needs per-topic membership vectors from the clusterer, \
                 which bertopic_core::Clusterer does not provide yet"
                    .to_string(),
            ));
        }
        Ok(())
    }

    /// BERTopic's `language` check: text is only reduced to ASCII when there is no
    /// embedder and the language is English.
    pub(crate) fn english(&self) -> bool {
        self.stages.embedder.is_none() && self.params.language == "english"
    }

    /// `fit_transform`: embed `docs` (unless `embeddings` are given), reduce, cluster,
    /// renumber topics by size, then extract their words, representative documents
    /// and aspects. Returns each document's topic and the clusterer's probabilities.
    pub fn fit_transform(&mut self, docs: &[&str], embeddings: Option<&Matrix>) -> Result<(Vec<Topic>, Option<Vec<f32>>)> {
        self.check_supported()?;
        let owned;
        let emb: &Matrix = match embeddings {
            Some(e) => e,
            None => {
                let embedder = self
                    .stages
                    .embedder
                    .as_deref()
                    .ok_or_else(|| Error::Param("no embeddings were given and there is no embedder".to_string()))?;
                owned = embedder.embed(docs)?;
                &owned
            }
        };
        check_len("embedding rows", emb.rows(), docs.len())?;

        let reduced = nan_to_num(self.stages.reducer.fit_transform(emb)?)?;
        let prediction = self.stages.clusterer.fit_predict(&reduced)?;
        check_len("cluster labels", prediction.topics.len(), docs.len())?;
        if let Some(p) = &prediction.probabilities {
            check_len("probabilities", p.len(), docs.len())?;
        }

        let mut topics = prediction.topics;
        let mut mapping: BTreeMap<Topic, Topic> = unique_sorted(&topics).into_iter().map(|t| (t, t)).collect();
        let nr = self.params.nr_topics;
        // BERTopic sorts by frequency and fine-tunes words only when it will not reduce.
        let sort = matches!(nr, None | Some(NrTopics::Fixed(0)));
        if sort {
            let step = frequency_order(&topics);
            compose(&mut mapping, &step);
            topics = remap(&topics, &step);
        }
        let ex = self.extract_topics(docs, &topics, Some(emb), Vectors::Docs(emb), sort)?;
        self.fitted = Some(Fitted {
            topics,
            probabilities: prediction.probabilities,
            topic_ids: ex.topic_ids,
            c_tf_idf: ex.c_tf_idf,
            topic_words: ex.main,
            aspects: ex.aspects.unwrap_or_default(),
            topic_embeddings: ex.embeddings,
            representative_docs: BTreeMap::new(),
            mapping,
        });
        match nr {
            None | Some(NrTopics::Fixed(0)) => {}
            Some(n) => self.reduce_fitted(docs, n, false)?,
        }
        self.save_representative_docs(docs)?;
        let f = self.fitted()?;
        Ok((f.topics.clone(), f.probabilities.clone()))
    }

    /// `transform`: place new documents in the fitted space, then assign each to its
    /// nearest cluster and map it to the current topic ids. Returns the topics and the
    /// clusterer's probabilities.
    pub fn transform(&self, docs: &[&str], embeddings: Option<&Matrix>) -> Result<(Vec<Topic>, Option<Vec<f32>>)> {
        self.check_supported()?;
        let f = self.fitted()?;
        let owned;
        let emb: &Matrix = match embeddings {
            Some(e) => e,
            None => {
                let embedder = self
                    .stages
                    .embedder
                    .as_deref()
                    .ok_or_else(|| Error::Param("no embeddings were given and there is no embedder".to_string()))?;
                owned = embedder.embed(docs)?;
                &owned
            }
        };
        check_len("embedding rows", emb.rows(), docs.len())?;
        let reduced = self.stages.reducer.transform(emb)?;
        let prediction = self.stages.clusterer.predict(&reduced)?;
        let topics = prediction
            .topics
            .iter()
            .map(|p| f.mapping.get(p).copied().unwrap_or(OUTLIER))
            .collect();
        Ok((topics, prediction.probabilities))
    }

    /// `find_topics`: the `top_n` topics whose embeddings are most similar to the
    /// embedding of `search_term`, most similar first, with their similarities.
    pub fn find_topics(&self, search_term: &str, top_n: usize) -> Result<(Vec<Topic>, Vec<f32>)> {
        let f = self.fitted()?;
        let embedder = self
            .stages
            .embedder
            .as_deref()
            .ok_or_else(|| Error::Param("find_topics needs an embedder; it cannot be used with custom embeddings alone".to_string()))?;
        let topic_embeddings = f
            .topic_embeddings
            .as_ref()
            .ok_or_else(|| Error::Other("the topics have no embeddings to search".to_string()))?;
        let query = embedder.embed(&[search_term])?;
        let q = query.row(0);
        let sims: Vec<f64> = (0..topic_embeddings.rows())
            .map(|r| cosine_f32(q, topic_embeddings.row(r)))
            .collect();
        // Ascending by similarity, the last `top_n` reversed: most similar first.
        let mut order: Vec<usize> = (0..sims.len()).collect();
        order.sort_by(|&a, &b| sims[a].total_cmp(&sims[b]).then(a.cmp(&b)));
        let picked: Vec<usize> = order[order.len().saturating_sub(top_n)..].iter().rev().copied().collect();
        Ok((
            picked.iter().map(|&i| f.topic_ids[i]).collect(),
            picked.iter().map(|&i| sims[i] as f32).collect(),
        ))
    }

    /// `reduce_topics`: merge topics down to `nr_topics` (average linkage on the
    /// topic embeddings, or on the c-TF-IDF rows when `use_ctfidf`), or by HDBSCAN for
    /// `NrTopics::Auto`. Then recompute the words and representative documents.
    pub fn reduce_topics(&mut self, docs: &[&str], nr_topics: NrTopics, use_ctfidf: bool) -> Result<()> {
        let n = self.fitted()?.topics.len();
        check_len("documents", docs.len(), n)?;
        self.params.nr_topics = Some(nr_topics);
        self.reduce_fitted(docs, nr_topics, use_ctfidf)?;
        self.save_representative_docs(docs)
    }

    /// `update_topics`: recompute the topic words for new topic assignments (default:
    /// the current ones), with new settings. Like BERTopic, this leaves the topic
    /// embeddings and the representative documents as they were.
    pub fn update_topics(&mut self, docs: &[&str], topics: Option<&[Topic]>, opts: UpdateOptions) -> Result<()> {
        let current = self.fitted()?.topics.clone();
        let new_topics = topics.map(<[Topic]>::to_vec).unwrap_or(current);
        check_len("documents", docs.len(), new_topics.len())?;
        self.params.top_n_words = opts.top_n_words;
        if let Some(v) = opts.vectorizer {
            self.stages.vectorizer = v;
        }
        if let Some(w) = opts.weighting {
            self.stages.weighting = w;
        }
        self.stages.representation = opts.representation;
        let ex = self.extract_topics(docs, &new_topics, None, Vectors::Keep, true)?;
        self.store(new_topics, ex)
    }

    /// Reduce the topics according to `nr` (BERTopic's `_reduce_topics`).
    fn reduce_fitted(&mut self, docs: &[&str], nr: NrTopics, use_ctfidf: bool) -> Result<()> {
        let initial = self.fitted()?.topic_ids.len();
        match nr {
            NrTopics::Fixed(n) if n >= initial => {
                let topics = self.fitted()?.topics.clone();
                let ex = self.extract_topics(docs, &topics, None, Vectors::Keywords, true)?;
                self.store(topics, ex)
            }
            NrTopics::Fixed(n) => {
                let mapped = agglomerate(self.fitted()?, n, use_ctfidf)?;
                self.apply_reduction(docs, mapped)
            }
            NrTopics::Auto => {
                let mapped = self.auto_mapping(use_ctfidf)?;
                self.apply_reduction(docs, mapped)
            }
        }
    }

    /// `_auto_reduce_topics`: HDBSCAN (`min_cluster_size=2`) on the normalised topic
    /// vectors. Each cluster takes its lowest topic id; unclustered topics keep theirs.
    fn auto_mapping(&mut self, use_ctfidf: bool) -> Result<BTreeMap<Topic, Topic>> {
        let (ids, outliers, matrix, topics) = {
            let f = self.fitted()?;
            let outliers = usize::from(f.topic_ids.first() == Some(&OUTLIER));
            (f.topic_ids.clone(), outliers, normalised_topic_vectors(f, use_ctfidf, outliers)?, f.topics.clone())
        };
        let clusterer = self
            .stages
            .reduction_clusterer
            .as_mut()
            .ok_or_else(|| Error::Param("nr_topics = Auto needs a reduction clusterer (HDBSCAN, min_cluster_size=2)".to_string()))?;
        let labels = clusterer.fit_predict(&matrix)?.topics;
        check_len("cluster labels", labels.len(), ids.len() - outliers)?;

        let mut lowest: BTreeMap<Topic, Topic> = BTreeMap::new();
        for (cluster, &id) in labels.iter().zip(&ids[outliers..]) {
            if *cluster != OUTLIER {
                let e = lowest.entry(*cluster).or_insert(id);
                *e = (*e).min(id);
            }
        }
        let position: BTreeMap<Topic, usize> = ids[outliers..].iter().copied().zip(0..).collect();
        Ok(unique_sorted(&topics)
            .into_iter()
            .map(|t| {
                let target = match position.get(&t) {
                    Some(&p) if labels[p] != OUTLIER => lowest[&labels[p]],
                    _ => t,
                };
                (t, target)
            })
            .collect())
    }

    /// Relabel topics by `mapped` (old id to new id, before renumbering), renumber by
    /// size, and merge the topic embeddings of the topics that were joined.
    fn apply_reduction(&mut self, docs: &[&str], mapped: BTreeMap<Topic, Topic>) -> Result<()> {
        let (final_topics, mapping, merge) = {
            let f = self.fitted()?;
            let old_topics = f.topics.clone();
            let pre = remap(&old_topics, &mapped);
            let step = frequency_order(&pre);
            let final_topics = remap(&pre, &step);
            let mut mapping = f.mapping.clone();
            compose(&mut mapping, &mapped);
            compose(&mut mapping, &step);
            let to: BTreeMap<Topic, Topic> = mapped
                .iter()
                .map(|(old, pre_id)| (*old, *step.get(pre_id).unwrap_or(&OUTLIER)))
                .collect();
            let old = f
                .topic_embeddings
                .clone()
                .ok_or_else(|| Error::Other("the topics have no embeddings to merge".to_string()))?;
            let merge = Merge {
                old_ids: f.topic_ids.clone(),
                old,
                sizes: sizes_in_order(&old_topics).into_iter().collect(),
                to,
            };
            (final_topics, mapping, merge)
        };
        let ex = self.extract_topics(docs, &final_topics, None, Vectors::Merged(merge), true)?;
        self.store(final_topics, ex)?;
        self.fitted_mut()?.mapping = mapping;
        Ok(())
    }

    /// Words, c-TF-IDF, aspects and topic embeddings for the documents labelled
    /// `topics` (BERTopic's `_extract_topics`).
    pub(crate) fn extract_topics(
        &mut self,
        docs: &[&str],
        topics: &[Topic],
        doc_embeddings: Option<&Matrix>,
        vectors: Vectors<'_>,
        fine_tune: bool,
    ) -> Result<Extracted> {
        let english = self.english();
        let ids = unique_sorted(topics);
        let mut by_topic: BTreeMap<Topic, Vec<&str>> = BTreeMap::new();
        for (&doc, &topic) in docs.iter().zip(topics) {
            by_topic.entry(topic).or_default().push(doc);
        }
        let pre: Vec<String> = ids
            .iter()
            .map(|t| preprocess(&by_topic[t].join(" "), english))
            .collect();
        let refs: Vec<&str> = pre.iter().map(String::as_str).collect();
        let counts = self.stages.vectorizer.fit_transform(&refs)?;
        let c = self.stages.weighting.fit_transform(&counts)?;
        let words: Vec<String> = self.stages.vectorizer.vocabulary().to_vec();

        let top_n = self.params.top_n_words;
        let base: TopicWords = ids.iter().copied().zip(top_words(&c, &words, top_n.max(30))).collect();
        let rep = &self.stages.representation;
        // Each document's weights, as BERTopic's `_extract_representative_docs` computes
        // them: the fitted vectorizer and weighting applied to the documents themselves.
        let doc_weights = if fine_tune && !(rep.main.is_empty() && rep.aspects.is_empty()) {
            Some(self.stages.weighting.transform(&self.stages.vectorizer.transform(docs)?)?)
        } else {
            None
        };
        let ctx = TopicContext {
            docs,
            doc_topics: topics,
            topic_ids: &ids,
            c_tf_idf: &c,
            vocabulary: &words,
            doc_weights: doc_weights.as_ref(),
            embedder: self.stages.embedder.as_deref(),
            doc_embeddings,
        };
        let main = if fine_tune && !rep.main.is_empty() {
            run_chain(&rep.main, &ctx, base.clone())?
        } else {
            truncate(&base, top_n)
        };
        let aspects = if fine_tune && !rep.aspects.is_empty() {
            let mut out = Vec::with_capacity(rep.aspects.len());
            for (name, chain) in &rep.aspects {
                let words = if chain.is_empty() {
                    truncate(&base, top_n)
                } else {
                    run_chain(chain, &ctx, base.clone())?
                };
                out.push((name.clone(), words));
            }
            Some(out)
        } else {
            None
        };

        let embeddings = match vectors {
            Vectors::Docs(emb) => Some(mean_per_topic(emb, topics, &ids)?),
            Vectors::Merged(merge) => Some(merge_embeddings(&merge, &ids)?),
            Vectors::Keywords => match self.stages.embedder.as_deref() {
                Some(e) => Some(keyword_embeddings(e, &main, top_n)?),
                None => None,
            },
            Vectors::Keep => None,
        };
        Ok(Extracted { topic_ids: ids, c_tf_idf: c, main, aspects, embeddings })
    }

    /// Store an extraction's results against the current topics.
    fn store(&mut self, topics: Vec<Topic>, ex: Extracted) -> Result<()> {
        let f = self.fitted_mut()?;
        f.topics = topics;
        f.topic_ids = ex.topic_ids;
        f.c_tf_idf = ex.c_tf_idf;
        f.topic_words = ex.main;
        if let Some(a) = ex.aspects {
            f.aspects = a;
        }
        if let Some(e) = ex.embeddings {
            f.topic_embeddings = Some(e);
        }
        Ok(())
    }

    pub(crate) fn fitted_mut(&mut self) -> Result<&mut Fitted> {
        self.fitted.as_mut().ok_or(Error::NotFitted("BERTopic"))
    }

    /// `_save_representative_docs`: the 3 documents per topic closest to its c-TF-IDF
    /// vector, drawn from 500 seeded samples per topic.
    fn save_representative_docs(&mut self, docs: &[&str]) -> Result<()> {
        let reps = {
            let f = self.fitted()?;
            representative_docs(f, docs, &*self.stages.vectorizer, &*self.stages.weighting)?
        };
        self.fitted_mut()?.representative_docs = reps;
        Ok(())
    }
}

/// Apply each representation in turn to the words (BERTopic's chain).
pub(crate) fn run_chain(chain: &[Box<dyn Representation>], ctx: &TopicContext<'_>, words: TopicWords) -> Result<TopicWords> {
    let mut current = words;
    for stage in chain {
        current = stage.extract(ctx, &current)?;
    }
    Ok(current)
}

fn truncate(words: &TopicWords, n: usize) -> TopicWords {
    words.iter().map(|(t, w)| (*t, w.iter().take(n).cloned().collect())).collect()
}

fn words_of(w: &[(String, f32)]) -> Vec<String> {
    w.iter().map(|(s, _)| s.clone()).collect()
}

/// BERTopic's topic label: the id, then the first four words.
fn topic_name(topic: Topic, words: Option<&Vec<(String, f32)>>) -> String {
    match words {
        Some(w) => {
            let first: Vec<&str> = w.iter().take(4).map(|(s, _)| s.as_str()).collect();
            format!("{topic}_{}", first.join("_"))
        }
        None => String::new(),
    }
}

fn check_len(what: &str, got: usize, want: usize) -> Result<()> {
    if got == want {
        Ok(())
    } else {
        Err(Error::Shape(format!("{what}: {got}, expected {want}")))
    }
}

fn unique_sorted(topics: &[Topic]) -> Vec<Topic> {
    let mut v = topics.to_vec();
    v.sort_unstable();
    v.dedup();
    v
}

/// Topic sizes in order of first appearance, as Python's `Counter` keeps them.
pub(crate) fn sizes_in_order(topics: &[Topic]) -> Vec<(Topic, usize)> {
    let mut order: Vec<(Topic, usize)> = Vec::new();
    let mut index: BTreeMap<Topic, usize> = BTreeMap::new();
    for &t in topics {
        match index.get(&t) {
            Some(&i) => order[i].1 += 1,
            None => {
                index.insert(t, order.len());
                order.push((t, 1));
            }
        }
    }
    order
}

/// `_sort_mappings_by_frequency`: topics by descending size (ties keep their first
/// appearance), numbered from 0. The outlier topic stays `-1`.
pub(crate) fn frequency_order(topics: &[Topic]) -> BTreeMap<Topic, Topic> {
    let mut sizes: Vec<(Topic, usize)> = sizes_in_order(topics).into_iter().filter(|(t, _)| *t != OUTLIER).collect();
    sizes.sort_by_key(|(_, n)| std::cmp::Reverse(*n));
    let mut map: BTreeMap<Topic, Topic> = sizes
        .iter()
        .enumerate()
        .map(|(rank, (t, _))| (*t, rank as Topic))
        .collect();
    map.insert(OUTLIER, OUTLIER);
    map
}

/// Relabel each topic by `map`, keeping topics it does not mention.
fn remap(topics: &[Topic], map: &BTreeMap<Topic, Topic>) -> Vec<Topic> {
    topics.iter().map(|t| *map.get(t).unwrap_or(t)).collect()
}

/// `TopicMapper` add: compose `mapping` (original to current) with `step`
/// (current to next). A topic `step` does not mention becomes `-1`.
fn compose(mapping: &mut BTreeMap<Topic, Topic>, step: &BTreeMap<Topic, Topic>) {
    for v in mapping.values_mut() {
        *v = *step.get(v).unwrap_or(&OUTLIER);
    }
}

/// `np.nan_to_num`: NaN to 0, infinities to the largest finite values.
fn nan_to_num(m: Matrix) -> Result<Matrix> {
    let (rows, cols) = (m.rows(), m.cols());
    let data = m
        .into_data()
        .into_iter()
        .map(|v| {
            if v.is_nan() {
                0.0
            } else if v == f32::INFINITY {
                f32::MAX
            } else if v == f32::NEG_INFINITY {
                f32::MIN
            } else {
                v
            }
        })
        .collect();
    Matrix::new(rows, cols, data)
}

fn cosine_f32(a: &[f32], b: &[f32]) -> f64 {
    let dot: f64 = a.iter().zip(b).map(|(x, y)| *x as f64 * *y as f64).sum();
    let na: f64 = a.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
    let nb: f64 = b.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
    if na == 0.0 || nb == 0.0 { 0.0 } else { dot / (na * nb) }
}

/// Each topic's mean document embedding, one row per topic id.
fn mean_per_topic(emb: &Matrix, topics: &[Topic], ids: &[Topic]) -> Result<Matrix> {
    let d = emb.cols();
    let mut sums = vec![0f64; ids.len() * d];
    let mut counts = vec![0usize; ids.len()];
    for (i, &t) in topics.iter().enumerate() {
        let k = ids.binary_search(&t).map_err(|_| Error::Other(format!("unknown topic {t}")))?;
        counts[k] += 1;
        for (s, v) in sums[k * d..(k + 1) * d].iter_mut().zip(emb.row(i)) {
            *s += *v as f64;
        }
    }
    let data = sums
        .chunks(d.max(1))
        .zip(&counts)
        .flat_map(|(row, &n)| row.iter().map(move |s| (s / n as f64) as f32))
        .collect();
    Matrix::new(ids.len(), d, data)
}

/// Each merged topic's embedding: the size-weighted mean of the topics that became it.
fn merge_embeddings(m: &Merge, ids: &[Topic]) -> Result<Matrix> {
    let d = m.old.cols();
    let mut sums = vec![0f64; ids.len() * d];
    let mut total = vec![0f64; ids.len()];
    for (k, old) in m.old_ids.iter().enumerate() {
        let new = m.to.get(old).ok_or_else(|| Error::Other(format!("topic {old} has no new id")))?;
        let g = ids.binary_search(new).map_err(|_| Error::Other(format!("topic {new} is missing")))?;
        let w = *m.sizes.get(old).unwrap_or(&0) as f64;
        total[g] += w;
        for (s, v) in sums[g * d..(g + 1) * d].iter_mut().zip(m.old.row(k)) {
            *s += w * *v as f64;
        }
    }
    let data = sums
        .chunks(d.max(1))
        .zip(&total)
        .flat_map(|(row, &t)| row.iter().map(move |s| (s / t) as f32))
        .collect();
    Matrix::new(ids.len(), d, data)
}

/// Each topic's embedding as the c-TF-IDF-weighted mean of its word embeddings
/// (BERTopic's `_create_topic_vectors` for keyword representations). The word slices
/// follow BERTopic: `n` words per topic, from the first topic's count.
fn keyword_embeddings(embedder: &dyn Embedder, words: &TopicWords, top_n: usize) -> Result<Matrix> {
    let topics: Vec<Topic> = words.keys().copied().collect();
    let first = topics.first().ok_or_else(|| Error::Other("no topics".to_string()))?;
    let n = words[first].len().min(top_n);
    let flat: Vec<&str> = topics.iter().flat_map(|t| words[t].iter().map(|(w, _)| w.as_str())).collect();
    let emb = embedder.embed(&flat)?;
    let d = emb.cols();
    let mut data = Vec::with_capacity(topics.len() * d);
    for (i, t) in topics.iter().enumerate() {
        let ws = &words[t];
        let mut weights: Vec<f64> = ws.iter().map(|(_, s)| *s as f64).collect();
        if weights.iter().sum::<f64>() == 0.0 {
            weights = vec![1.0; ws.len()];
        }
        let (a, b) = (i * n, (i * n + n).min(emb.rows()));
        if b.saturating_sub(a) != weights.len() {
            return Err(Error::Shape(format!(
                "topic {t}: {} word vectors for {} weights",
                b.saturating_sub(a),
                weights.len()
            )));
        }
        let total: f64 = weights.iter().sum();
        let mut mean = vec![0f64; d];
        for (r, w) in (a..b).zip(&weights) {
            for (m, v) in mean.iter_mut().zip(emb.row(r)) {
                *m += w * *v as f64;
            }
        }
        data.extend(mean.iter().map(|m| (m / total) as f32));
    }
    Matrix::new(topics.len(), d, data)
}

/// The topic embeddings, if they are what decides which topics to merge: unless
/// `use_ctfidf` is set or there are none, in which case the c-TF-IDF rows decide
/// (BERTopic's `select_topic_representation`).
fn chosen_embeddings(f: &Fitted, use_ctfidf: bool) -> Option<&Matrix> {
    f.topic_embeddings.as_ref().filter(|_| !use_ctfidf)
}

/// The condensed `1 - cosine` distances between the `n` topics after the outlier: their
/// embeddings when `use_ctfidf` is false and there are some, else their c-TF-IDF rows,
/// which stay sparse (see [`sparse_cosine_distances`]).
pub(crate) fn topic_distances(f: &Fitted, use_ctfidf: bool, outliers: usize, n: usize) -> Vec<f64> {
    let Some(e) = chosen_embeddings(f, use_ctfidf) else {
        return sparse_cosine_distances(&f.c_tf_idf, outliers..outliers + n);
    };
    let rows: Vec<Vec<f64>> = (outliers..outliers + n)
        .map(|r| e.row(r).iter().map(|v| f64::from(*v)).collect())
        .collect();
    let mut condensed = Vec::with_capacity(n * n.saturating_sub(1) / 2);
    for i in 0..n {
        for j in i + 1..n {
            condensed.push(1.0 - cosine_dense(&rows[i], &rows[j]));
        }
    }
    condensed
}

/// The topic vectors after the outlier, scaled to unit length (scikit-learn's
/// `normalize` in `_auto_reduce_topics`), as the matrix the reduction clusterer takes.
/// Zero rows stay zero.
fn normalised_topic_vectors(f: &Fitted, use_ctfidf: bool, outliers: usize) -> Result<Matrix> {
    let Some(e) = chosen_embeddings(f, use_ctfidf) else {
        return normalised_rows(&f.c_tf_idf, outliers..f.c_tf_idf.rows());
    };
    let rows: Vec<Vec<f32>> = (outliers..e.rows())
        .map(|r| {
            let row: Vec<f64> = e.row(r).iter().map(|v| f64::from(*v)).collect();
            let n = norm(&row);
            row.iter().map(|v| if n > 0.0 { (v / n) as f32 } else { *v as f32 }).collect()
        })
        .collect();
    Matrix::from_rows(&rows)
}

/// The given rows of `c` scaled to unit length, written as dense f32 rows straight from
/// their entries. A row's norm is the sum of squares of its dense form (the zeros add
/// nothing), so the matrix is the one normalising the dense rows gives, to the bit.
fn normalised_rows(c: &Csr, rows: std::ops::Range<usize>) -> Result<Matrix> {
    let n_rows = rows.len();
    // An empty matrix is 0x0, as `Matrix::from_rows` makes it.
    let width = if n_rows == 0 { 0 } else { c.cols() };
    let mut data = vec![0f32; n_rows * width];
    for (i, r) in rows.enumerate() {
        let (idx, val) = c.row(r);
        let n = norm(val);
        let out = &mut data[i * width..(i + 1) * width];
        for (&j, &v) in idx.iter().zip(val) {
            out[j] = if n > 0.0 { (v / n) as f32 } else { v as f32 };
        }
    }
    Matrix::new(n_rows, width, data)
}

/// `_reduce_to_n_topics`: the mapping from each topic to its cluster, where clusters
/// are found by average linkage on cosine distance and the outlier topic stays put.
fn agglomerate(f: &Fitted, n: usize, use_ctfidf: bool) -> Result<BTreeMap<Topic, Topic>> {
    let outliers = usize::from(f.topic_ids.first() == Some(&OUTLIER));
    let k = n
        .checked_sub(outliers)
        .filter(|k| *k > 0)
        .ok_or_else(|| bertopic_core::Error::Param(format!("cannot reduce to {n} topics")))?;
    let m = chosen_embeddings(f, use_ctfidf).map_or(f.c_tf_idf.rows(), Matrix::rows) - outliers;
    let dist = square(&topic_distances(f, use_ctfidf, outliers, m), m);
    let labels = average_linkage(&dist, k);
    let position: BTreeMap<Topic, usize> = f.topic_ids[outliers..].iter().copied().zip(0..).collect();
    Ok(unique_sorted(&f.topics)
        .into_iter()
        .map(|t| {
            let target = match position.get(&t) {
                Some(&p) => labels[p] as Topic,
                None => OUTLIER,
            };
            (t, target)
        })
        .collect())
}

/// The representative documents of each topic (`_extract_representative_docs`): the
/// topic's documents in the seeded sample, scored by cosine similarity to its c-TF-IDF
/// row; the three best are kept, best first.
fn representative_docs(
    f: &Fitted,
    docs: &[&str],
    vectorizer: &dyn Vectorizer,
    weighting: &dyn Weighting,
) -> Result<BTreeMap<Topic, Vec<String>>> {
    const SAMPLES: usize = 500;
    const REPRESENTATIVE: usize = 3;
    let mut sampled: BTreeMap<Topic, Vec<usize>> = BTreeMap::new();
    for row in sample_by_topic(&f.topics, SAMPLES, 42) {
        sampled.entry(f.topics[row]).or_default().push(row);
    }
    let mut out = BTreeMap::new();
    for (pos, &topic) in f.topic_ids.iter().enumerate() {
        let rows = sampled.remove(&topic).unwrap_or_default();
        if rows.is_empty() {
            out.insert(topic, Vec::new());
            continue;
        }
        let texts: Vec<&str> = rows.iter().map(|&i| docs[i]).collect();
        let weighted = weighting.transform(&vectorizer.transform(&texts)?)?;
        let (ti, tv) = f.c_tf_idf.row(pos);
        let topic_norm = norm(tv);
        let sims: Vec<f64> = (0..weighted.rows())
            .map(|r| {
                let (di, dv) = weighted.row(r);
                cosine_sparse((di, dv), norm(dv), (ti, tv), topic_norm)
            })
            .collect();
        let mut order: Vec<usize> = (0..rows.len()).collect();
        order.sort_by(|&a, &b| sims[b].total_cmp(&sims[a]).then(a.cmp(&b)));
        let k = REPRESENTATIVE.min(rows.len());
        out.insert(topic, order[..k].iter().map(|&o| docs[rows[o]].to_string()).collect());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::text::tests::sparse;

    #[test]
    fn agglomerate_distances_are_the_dense_ones_to_the_bit() {
        // What `agglomerate` used to build: the dense rows, 1 - cosine for every ordered
        // pair, 0 on the diagonal.
        let c = sparse(12, 300, 5);
        let dense = c.to_dense();
        for from in [0, 1] {
            let rows = &dense[from..];
            let n = rows.len();
            let got = square(&sparse_cosine_distances(&c, from..c.rows()), n);
            for i in 0..n {
                for j in 0..n {
                    let want = if i == j { 0.0 } else { 1.0 - cosine_dense(&rows[i], &rows[j]) };
                    assert_eq!(got[i][j].to_bits(), want.to_bits(), "({i}, {j}) from {from}");
                }
            }
        }
    }

    #[test]
    fn normalised_rows_are_the_dense_ones_to_the_bit() {
        // What `auto_mapping` used to build: the dense rows, each divided by its norm.
        let c = sparse(12, 300, 9);
        let dense = c.to_dense();
        for from in [0, 1, c.rows()] {
            let want: Vec<Vec<f32>> = dense[from..]
                .iter()
                .map(|row| {
                    let n = norm(row);
                    row.iter().map(|v| if n > 0.0 { (v / n) as f32 } else { *v as f32 }).collect()
                })
                .collect();
            let want = Matrix::from_rows(&want).unwrap();
            let got = normalised_rows(&c, from..c.rows()).unwrap();
            assert_eq!((got.rows(), got.cols()), (want.rows(), want.cols()), "from {from}");
            let bits = |m: &Matrix| m.data().iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&got), bits(&want), "from {from}");
        }
    }
}
