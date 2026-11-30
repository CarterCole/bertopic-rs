//! The fitted model: the topic tree, each document's path and word levels, and the
//! log likelihood trace.

use std::fmt;

use crate::sampler::HldaSampler;
use crate::{Corpus, HldaParams, Result};

/// One topic (node) of the fitted tree.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TopicNode {
    /// This node's id: its index in [`Hlda::nodes`]. Ids run depth-first from the
    /// root (0), visiting children with more documents first.
    pub id: usize,
    /// The parent's id, `None` for the root (tomotopy's `parent_topic`).
    pub parent: Option<usize>,
    /// The children's ids, ascending, so largest first (tomotopy's `children_topics`).
    /// Empty for a leaf.
    pub children: Vec<usize>,
    /// The depth of this node, 0 for the root and `depth - 1` for a leaf (tomotopy's
    /// `level`).
    pub level: usize,
    /// Documents whose path passes through this node (tomotopy's
    /// `num_docs_of_topic`). A node's count is the sum of its children's.
    pub num_docs: usize,
    /// Word tokens assigned to this node, over all its documents.
    pub num_words: usize,
    /// The words assigned to this node as (vocabulary id, count), most frequent
    /// first, ties by vocabulary id; only words with a nonzero count.
    pub word_counts: Vec<(u32, u32)>,
}

/// A fitted hierarchical LDA model: the topic tree, each document's path through it,
/// and the level of each of its words.
///
/// Every document's path runs from the root ([`root`](Hlda::root), node 0) down one
/// node per level to a leaf, and every word of the document is assigned to one node
/// on that path. Read the tree with [`nodes`](Hlda::nodes) (in depth-first order,
/// each with its parent, children, level and word counts), a node's documents with
/// [`node_docs`](Hlda::node_docs), a document's path with
/// [`doc_path`](Hlda::doc_path), and a node's words with
/// [`top_words`](Hlda::top_words); [`tree`](Hlda::tree) and `Display` print it all.
/// See the crate docs for the model and for how to tune it.
///
/// Accessors that take a node id or a document index panic if it is out of range.
///
/// With the `serde` feature the model serializes with all its parts (parameters,
/// vocabulary, documents, tree, assignments, log likelihood trace), and
/// deserializing checks that they are consistent, so a loaded model can't panic
/// later on an out-of-range id.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(try_from = "serde_check::Unchecked"))]
pub struct Hlda {
    params: HldaParams,
    vocabulary: Vec<String>,
    doc_words: Vec<Vec<u32>>,
    nodes: Vec<TopicNode>,
    doc_paths: Vec<Vec<usize>>,
    doc_levels: Vec<Vec<usize>>,
    log_likelihood: Vec<f64>,
}

impl Hlda {
    /// Fit hLDA to `corpus`: draw the initial state, run `params.iterations` Gibbs
    /// sweeps, and return the last state. Fails if a parameter is out of range or the
    /// corpus has an empty vocabulary.
    pub fn fit(corpus: &Corpus, params: &HldaParams) -> Result<Hlda> {
        let mut sampler = HldaSampler::new(corpus, params)?;
        for _ in 0..params.iterations {
            sampler.sweep();
        }
        Ok(sampler.into_model())
    }

    pub(crate) fn from_parts(
        params: HldaParams,
        vocabulary: Vec<String>,
        doc_words: Vec<Vec<u32>>,
        nodes: Vec<TopicNode>,
        doc_paths: Vec<Vec<usize>>,
        doc_levels: Vec<Vec<usize>>,
        log_likelihood: Vec<f64>,
    ) -> Hlda {
        Hlda { params, vocabulary, doc_words, nodes, doc_paths, doc_levels, log_likelihood }
    }

    /// The parameters the model was fitted with.
    pub fn params(&self) -> &HldaParams {
        &self.params
    }

    /// The tree's depth (levels per path, root included).
    pub fn depth(&self) -> usize {
        self.params.depth
    }

    /// The vocabulary, indexed by word id.
    pub fn vocabulary(&self) -> &[String] {
        &self.vocabulary
    }

    /// Every node of the tree, indexed by id, in depth-first order from the root.
    /// tomotopy's `live_k` is `nodes().len()`.
    pub fn nodes(&self) -> &[TopicNode] {
        &self.nodes
    }

    /// The node with this id.
    pub fn node(&self, id: usize) -> &TopicNode {
        &self.nodes[id]
    }

    /// The root node, whose topic every document shares.
    pub fn root(&self) -> &TopicNode {
        &self.nodes[0]
    }

    /// The nodes at `level` (0 for the root, `depth - 1` for the leaves), in id order.
    pub fn nodes_at(&self, level: usize) -> impl Iterator<Item = &TopicNode> {
        self.nodes.iter().filter(move |n| n.level == level)
    }

    /// The leaves (nodes at level `depth - 1`), in id order.
    pub fn leaves(&self) -> impl Iterator<Item = &TopicNode> {
        self.nodes_at(self.params.depth - 1)
    }

    /// The documents whose path passes through node `id`, in document order: every
    /// document for the root, a leaf's own documents for a leaf.
    pub fn node_docs(&self, id: usize) -> impl Iterator<Item = usize> + '_ {
        let level = self.nodes[id].level;
        self.doc_paths.iter().enumerate().filter(move |(_, p)| p[level] == id).map(|(d, _)| d)
    }

    /// Number of documents.
    pub fn num_docs(&self) -> usize {
        self.doc_paths.len()
    }

    /// Document `d`'s path: a node id per level, root first (tomotopy's
    /// `Document.path`).
    pub fn doc_path(&self, d: usize) -> &[usize] {
        &self.doc_paths[d]
    }

    /// Document `d`'s leaf, the last node of its path.
    pub fn doc_leaf(&self, d: usize) -> usize {
        self.doc_paths[d][self.params.depth - 1]
    }

    /// The level of each of document `d`'s words, in the document's word order.
    pub fn doc_levels(&self, d: usize) -> &[usize] {
        &self.doc_levels[d]
    }

    /// The node each of document `d`'s words is assigned to (its path's node at the
    /// word's level), in the document's word order.
    pub fn doc_topics(&self, d: usize) -> Vec<usize> {
        self.doc_levels[d].iter().map(|&l| self.doc_paths[d][l]).collect()
    }

    /// Document `d`'s words, as vocabulary ids.
    pub fn doc_words(&self, d: usize) -> &[u32] {
        &self.doc_words[d]
    }

    /// The log joint probability `ln p(w, z, c)` after initialisation (entry 0) and
    /// after each sweep (entry i): `params().iterations + 1` entries for a model from
    /// [`Hlda::fit`], one more than the sweeps run for one from [`HldaSampler`].
    pub fn log_likelihood(&self) -> &[f64] {
        &self.log_likelihood
    }

    /// The final log likelihood divided by the number of words (tomotopy's
    /// `ll_per_word`, though see the crate docs for how the path term differs).
    pub fn ll_per_word(&self) -> f64 {
        let words: usize = self.doc_words.iter().map(Vec::len).sum();
        self.log_likelihood.last().copied().unwrap_or(0.0) / words.max(1) as f64
    }

    /// Up to `n` of a node's words with their probability under the node's smoothed
    /// word distribution, `(count + eta) / (num_words + V eta)`, most probable first;
    /// only words with a nonzero count.
    pub fn top_words(&self, node: usize, n: usize) -> Vec<(&str, f64)> {
        let t = &self.nodes[node];
        let eta = self.params.eta;
        let denom = t.num_words as f64 + self.vocabulary.len() as f64 * eta;
        t.word_counts
            .iter()
            .take(n)
            .map(|&(w, c)| (self.vocabulary[w as usize].as_str(), (f64::from(c) + eta) / denom))
            .collect()
    }

    /// The tree as text, one node per line in depth-first order, the way tomotopy's
    /// `HLDAModel.summary()` prints its topics:
    /// `| ` then two spaces per level, `#id (words, documents) : ` and the node's
    /// `top_n` most frequent words.
    pub fn tree(&self, top_n: usize) -> String {
        let mut out = String::new();
        for node in &self.nodes {
            let words: Vec<&str> = self.top_words(node.id, top_n).into_iter().map(|(w, _)| w).collect();
            out.push_str(&format!(
                "| {}#{} ({}, {}) : {}\n",
                "  ".repeat(node.level),
                node.id,
                node.num_words,
                node.num_docs,
                words.join(" ")
            ));
        }
        out
    }
}

/// The tree with five words per node, as [`Hlda::tree`] (tomotopy's default
/// `topic_word_top_n`).
impl fmt::Display for Hlda {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.tree(5))
    }
}

/// Checking a deserialized model before it becomes an [`Hlda`].
#[cfg(feature = "serde")]
mod serde_check {
    use std::collections::BTreeMap;

    use super::{Hlda, TopicNode};
    use crate::HldaParams;

    /// An [`Hlda`] as read, before its parts are checked against each other.
    #[derive(serde::Deserialize)]
    pub(super) struct Unchecked {
        params: HldaParams,
        vocabulary: Vec<String>,
        doc_words: Vec<Vec<u32>>,
        nodes: Vec<TopicNode>,
        doc_paths: Vec<Vec<usize>>,
        doc_levels: Vec<Vec<usize>>,
        log_likelihood: Vec<f64>,
    }

    impl TryFrom<Unchecked> for Hlda {
        type Error = String;

        fn try_from(m: Unchecked) -> Result<Hlda, String> {
            check(&m)?;
            Ok(Hlda::from_parts(m.params, m.vocabulary, m.doc_words, m.nodes, m.doc_paths, m.doc_levels, m.log_likelihood))
        }
    }

    /// Everything the accessors index by, and the counts they report, against the
    /// assignments: what a fitted model always satisfies.
    fn check(m: &Unchecked) -> Result<(), String> {
        m.params.validate().map_err(|e| e.to_string())?;
        let depth = m.params.depth;
        let (n, v) = (m.nodes.len(), m.vocabulary.len());
        if n == 0 || v == 0 {
            return Err("a model needs a root and a vocabulary".into());
        }
        let docs = m.doc_words.len();
        if m.doc_paths.len() != docs || m.doc_levels.len() != docs {
            return Err(format!(
                "{docs} documents but {} paths and {} level lists",
                m.doc_paths.len(),
                m.doc_levels.len()
            ));
        }
        for (i, node) in m.nodes.iter().enumerate() {
            if node.id != i || node.level >= depth {
                return Err(format!("node {i} has id {} and level {}", node.id, node.level));
            }
            match node.parent {
                None if i == 0 && node.level == 0 => {}
                Some(p) if i > 0 && p < n && m.nodes[p].level + 1 == node.level && m.nodes[p].children.contains(&i) => {}
                _ => return Err(format!("node {i}'s parent {:?} doesn't hold it one level up", node.parent)),
            }
            if node.children.iter().any(|&c| c >= n || m.nodes[c].parent != Some(i)) {
                return Err(format!("node {i} lists a child that isn't its own"));
            }
            if node.word_counts.iter().any(|&(w, _)| w as usize >= v)
                || node.word_counts.windows(2).any(|p| (std::cmp::Reverse(p[0].1), p[0].0) >= (std::cmp::Reverse(p[1].1), p[1].0))
            {
                return Err(format!("node {i}'s word counts are out of range or out of order"));
            }
        }
        let mut num_docs = vec![0; n];
        let mut counts: Vec<BTreeMap<u32, u32>> = vec![BTreeMap::new(); n];
        for (d, ((words, path), levels)) in m.doc_words.iter().zip(&m.doc_paths).zip(&m.doc_levels).enumerate() {
            let on_tree = path.len() == depth
                && path.iter().enumerate().all(|(l, &k)| {
                    k < n && m.nodes[k].level == l && m.nodes[k].parent == l.checked_sub(1).map(|p| path[p])
                });
            if !on_tree {
                return Err(format!("document {d}'s path {path:?} isn't a root-to-leaf path"));
            }
            if levels.len() != words.len() || levels.iter().any(|&l| l >= depth) || words.iter().any(|&w| w as usize >= v) {
                return Err(format!("document {d}'s words or levels are out of range"));
            }
            for &k in path {
                num_docs[k] += 1;
            }
            for (&w, &l) in words.iter().zip(levels) {
                *counts[path[l]].entry(w).or_default() += 1;
            }
        }
        for (i, node) in m.nodes.iter().enumerate() {
            let mut recount: Vec<(u32, u32)> = counts[i].iter().map(|(&w, &c)| (w, c)).collect();
            recount.sort_by_key(|&(w, c)| (std::cmp::Reverse(c), w));
            let words: usize = recount.iter().map(|&(_, c)| c as usize).sum();
            if node.num_docs != num_docs[i] || node.num_words != words || node.word_counts != recount {
                return Err(format!("node {i}'s counts don't match the documents assigned to it"));
            }
            if node.children.is_empty() != (node.level + 1 == depth) {
                return Err(format!("node {i} is at level {} with {} children", node.level, node.children.len()));
            }
        }
        Ok(())
    }
}
