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
use crate::model::{BERTopic, Fitted};
use crate::text::{cosine_dense, norm, preprocess, top_words};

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

/// The condensed `1 - cosine` distances between the topics (outlier excluded): their
/// embeddings when `use_ctfidf` is false and there are some, else their c-TF-IDF rows.
fn topic_distances(f: &Fitted, use_ctfidf: bool, outliers: usize, n: usize) -> Vec<f64> {
    if f.topic_embeddings.is_none() || use_ctfidf {
        return sparse_cosine_distances(&f.c_tf_idf, outliers..outliers + n);
    }
    let rows = crate::model::topic_representation(f, use_ctfidf);
    let rows = &rows[outliers..];
    let mut condensed = Vec::with_capacity(n * n.saturating_sub(1) / 2);
    for i in 0..n {
        for j in i + 1..n {
            condensed.push(1.0 - cosine_dense(&rows[i], &rows[j]));
        }
    }
    condensed
}

/// The condensed `1 - cosine` distances between the given rows of `c`, without making the
/// rows dense: row `i` is spread into a buffer and each later row's entries look it up.
/// Columns are strictly increasing in each row, so a dot product adds the same nonzero
/// products in the same order as the sum over every column does, and each norm is the
/// same sum of squares. The distances are therefore those of [`cosine_dense`] on the
/// dense rows, to the bit (the zero products that sum skips can only change the sign of
/// a zero dot product, and `1 - 0` is `1 - -0`).
fn sparse_cosine_distances(c: &Csr, rows: std::ops::Range<usize>) -> Vec<f64> {
    let (from, n) = (rows.start, rows.len());
    let norms: Vec<f64> = rows.map(|r| norm(c.row(r).1)).collect();
    let mut condensed = Vec::with_capacity(n * n.saturating_sub(1) / 2);
    let mut spread = vec![0.0f64; c.cols()];
    for i in 0..n {
        let (ii, iv) = c.row(from + i);
        for (&k, &v) in ii.iter().zip(iv) {
            spread[k] = v;
        }
        for j in i + 1..n {
            let (ji, jv) = c.row(from + j);
            let dot: f64 = ji.iter().zip(jv).map(|(&k, &y)| spread[k] * y).sum();
            let (na, nb) = (norms[i], norms[j]);
            let cosine = if na == 0.0 || nb == 0.0 { 0.0 } else { dot / (na * nb) };
            condensed.push(1.0 - cosine);
        }
        for &k in ii {
            spread[k] = 0.0;
        }
    }
    condensed
}

/// The summed counts of each merge, as BERTopic's `bow[clustered_topics].sum(axis=0)`.
/// Each column adds the covered topics' counts in ascending topic order into a buffer,
/// as summing the rows one at a time does; a merge's columns are the union of its two
/// children's, which it takes over (each cluster is merged once).
struct MergedCounts<'a> {
    counts: &'a Csr,
    buffer: Vec<f64>,
    /// The columns of each cluster: the topics, then one per merge.
    columns: Vec<Vec<usize>>,
}

impl<'a> MergedCounts<'a> {
    fn new(counts: &'a Csr) -> MergedCounts<'a> {
        let columns = (0..counts.rows()).map(|r| counts.row(r).0.to_vec()).collect();
        MergedCounts { counts, buffer: vec![0.0; counts.cols()], columns }
    }

    /// The counts of the merge of clusters `left` and `right`, which cover `topics`
    /// (ascending), as one row. The merge becomes the next cluster.
    fn merge(&mut self, left: usize, right: usize, topics: &[usize]) -> Csr {
        let a = std::mem::take(&mut self.columns[left]);
        let b = std::mem::take(&mut self.columns[right]);
        let columns = union_sorted(&a, &b);
        for &t in topics {
            let (idx, val) = self.counts.row(t);
            for (&j, &v) in idx.iter().zip(val) {
                self.buffer[j] += v;
            }
        }
        let values: Vec<f64> = columns.iter().map(|&j| std::mem::replace(&mut self.buffer[j], 0.0)).collect();
        let row = Csr::new(1, self.counts.cols(), vec![0, columns.len()], columns.clone(), values)
            .expect("summed counts are valid");
        self.columns.push(columns);
        row
    }
}

/// The sorted union of two strictly increasing lists.
fn union_sorted(a: &[usize], b: &[usize]) -> Vec<usize> {
    let mut out = Vec::with_capacity(a.len().max(b.len()));
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => {
                out.push(a[i]);
                i += 1;
            }
            std::cmp::Ordering::Greater => {
                out.push(b[j]);
                j += 1;
            }
            std::cmp::Ordering::Equal => {
                out.push(a[i]);
                i += 1;
                j += 1;
            }
        }
    }
    out.extend_from_slice(&a[i..]);
    out.extend_from_slice(&b[j..]);
    out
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
        let condensed = topic_distances(f, use_ctfidf, outliers, n);
        let mut square = vec![vec![0.0f64; n]; n];
        let mut k = 0;
        for i in 0..n {
            for j in i + 1..n {
                square[i][j] = condensed[k];
                square[j][i] = condensed[k];
                k += 1;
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
        let mut merged_counts = MergedCounts::new(&counts);
        let mut table = Vec::with_capacity(merges.len());
        for (i, m) in merges.iter().enumerate() {
            let (left, right) = if right_first[i] { (m.right, m.left) } else { (m.left, m.right) };
            // Each cluster is merged once, so its leaves can be taken.
            let mut covered = std::mem::take(&mut leaves_of[left]);
            covered.append(&mut std::mem::take(&mut leaves_of[right]));
            covered.sort_unstable();
            leaves_of.push(covered.clone());

            let grouped = merged_counts.merge(m.left, m.right, &covered);
            let weighted = self.stages.weighting.transform(&grouped)?;
            // Only a representation chain reads the merge's documents.
            let selection: Vec<&str> = if self.stages.representation.main.is_empty() {
                Vec::new()
            } else {
                let mut in_merge = vec![false; n];
                for &c in &covered {
                    in_merge[c] = true;
                }
                docs.iter()
                    .zip(&f.topics)
                    .filter(|(_, t)| **t != OUTLIER && in_merge.get(**t as usize) == Some(&true))
                    .map(|(d, _)| *d)
                    .collect()
            };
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

#[cfg(test)]
mod tests {
    use super::*;

    /// A sparse matrix with a fixed pseudo-random pattern, including negative values (as
    /// bm25 weighting can give) and an empty row.
    fn sparse(rows: usize, cols: usize, seed: u64) -> Csr {
        let mut state = seed;
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) as f64 / (1u64 << 31) as f64
        };
        let dense: Vec<Vec<f64>> = (0..rows)
            .map(|r| {
                (0..cols)
                    .map(|_| {
                        let x = next();
                        if r == 2 || x < 0.7 { 0.0 } else { (next() - 0.2) * 3.0 }
                    })
                    .collect()
            })
            .collect();
        Csr::from_dense(&dense, cols).unwrap()
    }

    #[test]
    fn sparse_distances_are_the_dense_ones_to_the_bit() {
        let c = sparse(12, 300, 7);
        let dense = c.to_dense();
        for from in [0, 1] {
            let got = sparse_cosine_distances(&c, from..c.rows());
            let mut want = Vec::new();
            for i in from..c.rows() {
                for j in i + 1..c.rows() {
                    want.push(1.0 - cosine_dense(&dense[i], &dense[j]));
                }
            }
            assert_eq!(got.len(), want.len());
            for (k, (g, w)) in got.iter().zip(&want).enumerate() {
                assert_eq!(g.to_bits(), w.to_bits(), "pair {k}: {g} vs {w}");
            }
        }
    }

    #[test]
    fn merged_counts_are_the_row_sums_in_topic_order() {
        // Non-integer counts, so that the order of the additions shows.
        let c = sparse(6, 80, 11);
        let merges = [(0, 3), (1, 6), (2, 5), (4, 7), (8, 9)];
        let mut merged = MergedCounts::new(&c);
        let mut leaves: Vec<Vec<usize>> = (0..6).map(|i| vec![i]).collect();
        for (l, r) in merges {
            let mut covered = leaves[l].clone();
            covered.extend(&leaves[r]);
            covered.sort_unstable();
            leaves.push(covered.clone());
            let got = merged.merge(l, r, &covered);
            // The sum one row at a time, as the hierarchy used to build it.
            let mut sums: BTreeMap<usize, f64> = BTreeMap::new();
            for &t in &covered {
                let (idx, val) = c.row(t);
                for (&j, &v) in idx.iter().zip(val) {
                    *sums.entry(j).or_insert(0.0) += v;
                }
            }
            let (gi, gv) = got.row(0);
            assert_eq!(gi, sums.keys().copied().collect::<Vec<_>>().as_slice(), "columns of {l} + {r}");
            let want: Vec<u64> = sums.values().map(|v| v.to_bits()).collect();
            assert_eq!(gv.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), want, "sums of {l} + {r}");
        }
    }
}
