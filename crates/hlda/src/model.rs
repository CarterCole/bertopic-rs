//! The fitted model: the topic tree, each document's path and word levels, and the
//! log likelihood trace.

use std::fmt;

use crate::sampler::HldaSampler;
use crate::{Corpus, HldaParams, Result};

/// One topic (node) of the fitted tree.
#[derive(Clone, Debug, PartialEq)]
pub struct TopicNode {
    /// This node's id: its index in [`Hlda::nodes`]. Ids run depth-first from the
    /// root (0), visiting children with more documents first.
    pub id: usize,
    /// The parent's id, `None` for the root (tomotopy's `parent_topic`).
    pub parent: Option<usize>,
    /// The children's ids, ascending (tomotopy's `children_topics`).
    pub children: Vec<usize>,
    /// The depth of this node, 0 for the root (tomotopy's `level`).
    pub level: usize,
    /// Documents whose path passes through this node (tomotopy's
    /// `num_docs_of_topic`).
    pub num_docs: usize,
    /// Words assigned to this node, over all documents.
    pub num_words: usize,
    /// The words assigned to this node as (vocabulary id, count), most frequent
    /// first, ties by vocabulary id; only words with a nonzero count.
    pub word_counts: Vec<(u32, u32)>,
}

/// A fitted hierarchical LDA model. See the crate docs for the model and an example.
#[derive(Clone, Debug)]
pub struct Hlda {
    params: HldaParams,
    vocab: Vec<String>,
    docs: Vec<Vec<u32>>,
    nodes: Vec<TopicNode>,
    paths: Vec<Vec<usize>>,
    levels: Vec<Vec<usize>>,
    log_likelihood: Vec<f64>,
}

impl Hlda {
    /// Fit hLDA to `corpus`: draw the initial state, run `params.iterations` Gibbs
    /// sweeps, and return the last state.
    pub fn fit(corpus: &Corpus, params: &HldaParams) -> Result<Hlda> {
        let mut sampler = HldaSampler::new(corpus, params)?;
        for _ in 0..params.iterations {
            sampler.sweep();
        }
        Ok(sampler.into_model())
    }

    pub(crate) fn from_parts(
        params: HldaParams,
        vocab: Vec<String>,
        docs: Vec<Vec<u32>>,
        nodes: Vec<TopicNode>,
        paths: Vec<Vec<usize>>,
        levels: Vec<Vec<usize>>,
        log_likelihood: Vec<f64>,
    ) -> Hlda {
        Hlda { params, vocab, docs, nodes, paths, levels, log_likelihood }
    }

    /// The parameters the model was fitted with.
    pub fn params(&self) -> &HldaParams {
        &self.params
    }

    /// The tree's depth (levels per path).
    pub fn depth(&self) -> usize {
        self.params.depth
    }

    /// The vocabulary, indexed by word id.
    pub fn vocabulary(&self) -> &[String] {
        &self.vocab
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

    /// The root node.
    pub fn root(&self) -> &TopicNode {
        &self.nodes[0]
    }

    /// The leaves (nodes at level `depth - 1`), in id order.
    pub fn leaves(&self) -> impl Iterator<Item = &TopicNode> {
        self.nodes.iter().filter(|n| n.level + 1 == self.params.depth)
    }

    /// Number of documents.
    pub fn num_docs(&self) -> usize {
        self.paths.len()
    }

    /// Document `d`'s path: a node id per level, root first (tomotopy's
    /// `Document.path`).
    pub fn doc_path(&self, d: usize) -> &[usize] {
        &self.paths[d]
    }

    /// Document `d`'s leaf, the last node of its path.
    pub fn doc_leaf(&self, d: usize) -> usize {
        self.paths[d][self.params.depth - 1]
    }

    /// The level of each of document `d`'s words, in the document's word order.
    pub fn doc_levels(&self, d: usize) -> &[usize] {
        &self.levels[d]
    }

    /// The node each of document `d`'s words is assigned to (its path's node at the
    /// word's level), in the document's word order.
    pub fn doc_topics(&self, d: usize) -> Vec<usize> {
        self.levels[d].iter().map(|&l| self.paths[d][l]).collect()
    }

    /// Document `d`'s words, as vocabulary ids.
    pub fn doc_words(&self, d: usize) -> &[u32] {
        &self.docs[d]
    }

    /// The log joint probability `ln p(w, z, c)` after initialisation (entry 0) and
    /// after each sweep (entry i), so `params().iterations + 1` entries.
    pub fn log_likelihood(&self) -> &[f64] {
        &self.log_likelihood
    }

    /// The final log likelihood divided by the number of words (tomotopy's
    /// `ll_per_word`, though see the crate docs for how the path term differs).
    pub fn ll_per_word(&self) -> f64 {
        let words: usize = self.docs.iter().map(Vec::len).sum();
        self.log_likelihood.last().copied().unwrap_or(0.0) / words.max(1) as f64
    }

    /// Up to `n` of a node's words with their probability under the node's smoothed
    /// word distribution, `(count + eta) / (num_words + V eta)`, most probable first;
    /// only words with a nonzero count.
    pub fn top_words(&self, node: usize, n: usize) -> Vec<(&str, f64)> {
        let t = &self.nodes[node];
        let eta = self.params.eta;
        let denom = t.num_words as f64 + self.vocab.len() as f64 * eta;
        t.word_counts
            .iter()
            .take(n)
            .map(|&(w, c)| (self.vocab[w as usize].as_str(), (f64::from(c) + eta) / denom))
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
