//! The topic hierarchy: `hierarchical_topics` and `get_topic_tree`, following
//! BERTopic's methods of those names in `bertopic/_bertopic.py`.
//!
//! The hierarchy is Ward's linkage on the condensed `1 - cosine` distances between the
//! topics' c-TF-IDF rows (or their embeddings), with each merge's children placed by an
//! exact optimal leaf order (see [`crate::linkage::optimal_leaf_flips`]). For every merge
//! BERTopic then names the merged topics from the c-TF-IDF of their joined documents.

use std::collections::BTreeMap;

use bertopic_core::{Csr, Error, Result, Topic, TopicContext, TopicWords, OUTLIER};

use crate::linkage::{optimal_leaf_flips, ward};
use crate::model::BERTopic;
use crate::text::{cosine_dense, preprocess, top_words};

/// One merge of the hierarchy: a row of BERTopic's `hierarchical_topics` table.
#[derive(Clone, Debug, PartialEq)]
pub struct HierarchyRow {
    /// The merged topic's id: `n + row`, where `n` is the number of topics (outlier
    /// excluded).
    pub parent_id: i64,
    /// The merged topic's name: its first five words.
    pub parent_name: String,
    /// The topics it covers, ascending.
    pub topics: Vec<Topic>,
    /// The left child: a topic id, or the parent id of an earlier merge.
    pub child_left_id: i64,
    /// The left child's name: its words, or the parent name of an earlier merge.
    pub child_left_name: String,
    /// The right child, as for the left one.
    pub child_right_id: i64,
    /// The right child's name, as for the left one.
    pub child_right_name: String,
    /// The distance at which the children merge.
    pub distance: f64,
}

/// The first five words of a topic, joined with `_` (BERTopic's `"_".join(...)[:5]`).
fn name_of(words: &[(String, f32)]) -> String {
    words.iter().take(5).map(|(w, _)| w.as_str()).collect::<Vec<_>>().join("_")
}

/// The counts of the given rows of `m`, summed into one row.
fn sum_rows(m: &Csr, rows: &[usize]) -> Csr {
    let mut sums: BTreeMap<usize, f64> = BTreeMap::new();
    for &r in rows {
        let (idx, val) = m.row(r);
        for (&j, &v) in idx.iter().zip(val) {
            *sums.entry(j).or_insert(0.0) += v;
        }
    }
    let indices: Vec<usize> = sums.keys().copied().collect();
    let values: Vec<f64> = sums.values().copied().collect();
    Csr::new(1, m.cols(), vec![0, indices.len()], indices, values).expect("summed counts are valid")
}

impl BERTopic {
    /// The topic hierarchy: one row per merge, best (largest parent id) first. `docs`
    /// are the documents the model was fitted on. With `use_ctfidf`, topics are compared
    /// by their c-TF-IDF rows; otherwise by their embeddings.
    ///
    /// Topic ids must be `0..n` (the outlier topic excluded), as they are after fitting
    /// or reducing. BERTopic adds random noise to tied merge distances so that its table
    /// is unique; this keeps the exact distances, which differ from BERTopic's only in
    /// that case.
    pub fn hierarchical_topics(&self, docs: &[&str], use_ctfidf: bool) -> Result<Vec<HierarchyRow>> {
        let f = self.fitted()?;
        if docs.len() != f.topics.len() {
            return Err(Error::Shape(format!("{} documents for {} topics", docs.len(), f.topics.len())));
        }
        let outliers = usize::from(f.topic_ids.first() == Some(&OUTLIER));
        let ids = &f.topic_ids[outliers..];
        let n = ids.len();
        if n < 2 {
            return Err(Error::Param("a topic hierarchy needs at least two topics".to_string()));
        }
        if ids.iter().enumerate().any(|(i, &t)| t != i as Topic) {
            return Err(Error::Param(format!(
                "the hierarchy needs topic ids 0..{n} (the outlier excluded), got {ids:?}"
            )));
        }

        // Ward's linkage on the condensed 1 - cosine distances.
        let rows = crate::model::topic_representation(f, use_ctfidf);
        let rows = &rows[outliers..];
        let mut condensed = Vec::with_capacity(n * (n - 1) / 2);
        let mut square = vec![vec![0.0f64; n]; n];
        for i in 0..n {
            for j in i + 1..n {
                let d = 1.0 - cosine_dense(&rows[i], &rows[j]);
                condensed.push(d);
                square[i][j] = d;
                square[j][i] = d;
            }
        }
        let merges = ward(&condensed, n);
        let right_first = optimal_leaf_flips(&merges, n, &square);

        // The c-TF-IDF of each merge's documents, from the counts of the topics it covers.
        let english = self.english();
        let mut by_topic: BTreeMap<Topic, Vec<&str>> = BTreeMap::new();
        for (&doc, &topic) in docs.iter().zip(&f.topics) {
            if topic != OUTLIER {
                by_topic.entry(topic).or_default().push(doc);
            }
        }
        let joined: Vec<String> = ids.iter().map(|t| preprocess(&by_topic[t].join(" "), english)).collect();
        let joined_refs: Vec<&str> = joined.iter().map(String::as_str).collect();
        let counts = self.stages.vectorizer.transform(&joined_refs)?;
        let vocabulary = self.stages.vectorizer.vocabulary().to_vec();

        // Names of the merges so far (a child merge is named by its parent name).
        let mut merge_names: Vec<String> = Vec::with_capacity(merges.len());
        let mut leaves_of: Vec<Vec<usize>> = (0..n).map(|i| vec![i]).collect();
        let mut table = Vec::with_capacity(merges.len());
        for (i, m) in merges.iter().enumerate() {
            let (left, right) = if right_first[i] { (m.right, m.left) } else { (m.left, m.right) };
            let mut covered = leaves_of[left].clone();
            covered.extend(&leaves_of[right]);
            covered.sort_unstable();
            leaves_of.push(covered.clone());

            let grouped = sum_rows(&counts, &covered);
            let weighted = self.stages.weighting.transform(&grouped)?;
            let selection: Vec<&str> = docs
                .iter()
                .zip(&f.topics)
                .filter(|(_, t)| **t != OUTLIER && covered.contains(&(**t as usize)))
                .map(|(d, _)| *d)
                .collect();
            let words = self.merged_words(&weighted, &selection, &vocabulary)?;
            let parent_name = name_of(&words);

            // BERTopic's table keeps each child's id as it is in the linkage: a topic, or
            // `n + row` for an earlier merge. The name of such a child is its merge's name.
            let child = |c: usize| -> (i64, String) {
                if c < n {
                    (c as i64, name_of(&f.topic_words[&(c as Topic)]))
                } else {
                    (c as i64, merge_names[c - n].clone())
                }
            };
            let (left_id, left_name) = child(left);
            let (right_id, right_name) = child(right);
            merge_names.push(parent_name.clone());
            table.push(HierarchyRow {
                parent_id: (n + i) as i64,
                parent_name,
                topics: covered.iter().map(|&c| c as Topic).collect(),
                child_left_id: left_id,
                child_left_name: left_name,
                child_right_id: right_id,
                child_right_name: right_name,
                distance: m.distance,
            });
        }
        table.reverse();
        Ok(table)
    }

    /// The words of a merged topic: the best words of its c-TF-IDF row, through the main
    /// representation chain when there is one (BERTopic's `_extract_words_per_topic`).
    fn merged_words(&self, weighted: &Csr, selection: &[&str], vocabulary: &[String]) -> Result<Vec<(String, f32)>> {
        let top_n = self.params.top_n_words;
        let base: TopicWords = [(0, top_words(weighted, vocabulary, top_n.max(30)).remove(0))].into_iter().collect();
        let rep = &self.stages.representation;
        let words = if rep.main.is_empty() {
            base.into_iter().map(|(t, w)| (t, w.into_iter().take(top_n).collect())).collect()
        } else {
            let doc_topics = vec![0; selection.len()];
            let ctx = TopicContext {
                docs: selection,
                doc_topics: &doc_topics,
                topic_ids: &[0],
                c_tf_idf: weighted,
                vocabulary,
                doc_weights: None,
                embedder: self.stages.embedder.as_deref(),
                doc_embeddings: None,
            };
            crate::model::run_chain(&rep.main, &ctx, base)?
        };
        Ok(words.get(&0).cloned().unwrap_or_default())
    }

    /// The hierarchy as text (BERTopic's `get_topic_tree`). Leaves are marked `■` with
    /// their topic id; a leaf merged at or beyond `max_distance` is marked `O`. The
    /// default `max_distance` is one more than the largest merge distance.
    pub fn get_topic_tree(hier: &[HierarchyRow], max_distance: Option<f64>, tight_layout: bool) -> String {
        if hier.is_empty() {
            return ".\n".to_string();
        }
        let width = if tight_layout { 1 } else { 4 };
        let max_distance = max_distance.unwrap_or_else(|| hier.iter().map(|r| r.distance).fold(f64::MIN, f64::max) + 1.0);
        let max_original_topic = hier.iter().map(|r| r.parent_id).min().unwrap_or(0) - 1;

        // Names by child id: left children first, then right children overwrite them.
        let mut name_of_id: BTreeMap<i64, String> = BTreeMap::new();
        for r in hier {
            name_of_id.insert(r.child_left_id, r.child_left_name.clone());
        }
        for r in hier {
            name_of_id.insert(r.child_right_id, r.child_right_name.clone());
        }
        let name_of_id: BTreeMap<i64, String> = name_of_id.into_iter().map(|(k, v)| (k, v.chars().take(100).collect())).collect();
        let children: BTreeMap<i64, (i64, i64)> = hier.iter().map(|r| (r.parent_id, (r.child_left_id, r.child_right_id))).collect();
        let distance_of = |node: i64| -> f64 {
            hier.iter()
                .find(|r| r.child_left_id == node || r.child_right_id == node)
                .map_or(10.0, |r| r.distance)
        };

        let start = hier.iter().map(|r| r.parent_id).max().unwrap_or(0);
        let mut out = String::from(".\n");
        let name = |node: i64| name_of_id.get(&node).cloned().unwrap_or_default();
        let cx = RenderCtx {
            start,
            max_original_topic,
            max_distance,
            width,
            children: &children,
            name: &name,
            distance_of: &distance_of,
        };
        render(&mut out, &cx, start, None, "");
        out
    }
}

/// What the tree renderer needs, gathered once.
struct RenderCtx<'a> {
    start: i64,
    max_original_topic: i64,
    max_distance: f64,
    width: usize,
    children: &'a BTreeMap<i64, (i64, i64)>,
    name: &'a dyn Fn(i64) -> String,
    distance_of: &'a dyn Fn(i64) -> f64,
}

/// BERTopic's `_tree`: appends the lines for `node` and its subtree. `indent` is the
/// prefix the children's lines start with; the caller has already written `node`'s own
/// branch mark.
fn render(out: &mut String, cx: &RenderCtx<'_>, node: i64, grandpa: Option<i64>, indent: &str) {
    if node != cx.start {
        if grandpa.is_some() {
            if node <= cx.max_original_topic {
                if (cx.distance_of)(node) < cx.max_distance {
                    out.push_str(&format!("■──{} ── Topic: {node}\n", (cx.name)(node)));
                } else {
                    out.push_str("O \n");
                }
            } else {
                out.push_str(&(cx.name)(node));
                out.push('\n');
            }
        } else {
            out.push_str(&(cx.name)(node));
        }
    }
    let Some(&(left, right)) = cx.children.get(&node) else {
        return;
    };
    // The left child is not last, so its line has a branch and its own children are
    // carried on a bar; the right child is last, so it leaves a blank instead.
    out.push_str(indent);
    out.push_str("├─");
    render(out, cx, left, Some(node), &format!("{indent}│{}", " ".repeat(cx.width)));
    out.push_str(indent);
    out.push_str("└─");
    render(out, cx, right, Some(node), &format!("{indent}{}", " ".repeat(cx.width + 1)));
}
