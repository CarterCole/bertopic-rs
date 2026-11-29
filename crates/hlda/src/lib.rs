//! Hierarchical LDA (hLDA): topics arranged in a tree, learned from word
//! co-occurrence alone.
//!
//! The model is Blei, Griffiths & Jordan, "The nested Chinese restaurant process and
//! Bayesian nonparametric inference of topic hierarchies" (JACM 57(2), 2010), with
//! the parameters of tomotopy's `HLDAModel`. It sits in this workspace beside
//! BERTopic for comparison: BERTopic groups documents by embedding and builds its
//! hierarchy by merging those groups afterwards, while hLDA builds the hierarchy and
//! the topics together, from which words occur together.
//!
//! # The model
//!
//! A tree of fixed `depth` holds one topic (a distribution over the vocabulary,
//! drawn from a symmetric Dirichlet with parameter `eta`) at every node. Each
//! document takes one path from the root to a leaf, drawn from the nested Chinese
//! restaurant process: at each node it follows an existing child with probability
//! proportional to the number of documents already through that child, or opens a new
//! one with probability proportional to `gamma`. Each document then draws a
//! distribution over its path's levels from a Dirichlet with parameter `alpha`, and
//! each of its words picks a level from that and a word from that level's node's
//! topic. So the root's topic is shared by every document, a node near the root by
//! many, and a leaf by few: general words rise to the top and specific ones sink.
//!
//! The tree is unbounded in width: the number of nodes at each level is inferred.
//!
//! # Fitting
//!
//! Collapsed Gibbs sampling (the topics and level proportions are integrated out), as
//! in the paper's section 5. One sweep visits each document in order and
//!
//! 1. takes it out of the tree (pruning nodes left with no documents), then draws a
//!    new path from `p(c_d | rest) ∝ p(c_d | c_-d, gamma) p(w_d | c, w_-d, z, eta)`,
//!    scoring every existing root-to-leaf path and every way of branching off the
//!    tree at any level with new nodes, and seats it there;
//! 2. redraws the level of each of its words from
//!    `p(z = l | rest) ∝ (n_{d,l} + alpha_l) (n_{c_l,w} + eta) / (n_{c_l} + V eta)`.
//!
//! [`Hlda::fit`] runs `iterations` sweeps and returns the last state.
//! [`HldaSampler`] runs them one at a time.
//!
//! # Choices, against the paper and tomotopy
//!
//! - **Level prior.** The paper draws each document's level proportions from a
//!   stick-breaking GEM(m, π) distribution, which allows an unbounded depth; this crate
//!   follows tomotopy (and the paper's fixed-depth special case, the 2004 NIPS
//!   version): a Dirichlet over the `depth` levels, symmetric with `alpha` or one
//!   value per level ([`Alpha`]).
//! - **Fixed hyperparameters.** The paper resamples `eta`, `gamma`, `m` and `π` by
//!   Metropolis-Hastings during sampling; this crate, like tomotopy, keeps `alpha`,
//!   `eta` and `gamma` fixed.
//! - **Initialisation** ([`Init`]). By default each word type starts at a level set
//!   by its document frequency (widespread words at the root), then documents are
//!   seated one at a time on paths from the paper's full conditional. tomotopy's
//!   uniformly random levels (`Init::Random`) leave the sampler stuck far from planted
//!   trees (by hundreds of nats of log joint), because whole word types start at the
//!   wrong level.
//! - **Extra moves** (`extra_moves`, default on). Two Metropolis-Hastings moves that
//!   keep the exact posterior: a document's path and levels proposed together, and a
//!   word's tokens swapped between a node's level and the next. `tests/exact.rs`
//!   checks, by enumerating every state of tiny corpora, that the sampler with and
//!   without them visits states in proportion to the exact posterior.
//! - **Log likelihood.** [`Hlda::log_likelihood`] is the log joint `ln p(w, z, c)`
//!   with topics and level proportions integrated out ([`LogLikelihood`]). Its words
//!   and levels terms are tomotopy's; its path term is the exact nCRP probability of
//!   the tree (a CRP over each internal node's documents), where tomotopy multiplies
//!   each document's current `m_child / (m_parent + gamma)` ratios.
//! - **Defaults** are tomotopy's: `depth` 2, `alpha` 0.1, `eta` 0.01, `gamma` 0.1. The
//!   seed defaults to 0 (tomotopy draws one at random), and `iterations` to 1000.
//! - **Top words** ([`Hlda::top_words`]) are ranked by count, ties alphabetically by
//!   vocabulary id, and only words with a nonzero count are listed.
//! - **The final state**, not the most probable one seen, is what is returned.
//!
//! # Example
//!
//! ```
//! use hlda::{Corpus, Hlda, HldaParams};
//!
//! let docs = vec![
//!     vec!["ball", "goal", "team", "the"],
//!     vec!["goal", "team", "score", "the"],
//!     vec!["oven", "bread", "bake", "the"],
//!     vec!["bread", "flour", "bake", "the"],
//! ];
//! let corpus = Corpus::from_tokens(&docs);
//! let params = HldaParams { depth: 2, iterations: 50, seed: 7, ..HldaParams::default() };
//! let model = Hlda::fit(&corpus, &params).unwrap();
//! assert_eq!(model.root().num_docs, 4);
//! assert_eq!(model.doc_path(0)[0], 0); // every path starts at the root
//! print!("{model}"); // the tree, as tomotopy's summary prints it
//! ```

mod model;
mod rng;
mod sampler;

use std::collections::{BTreeMap, BTreeSet};

pub use model::{Hlda, TopicNode};
pub use sampler::HldaSampler;

/// What can go wrong building a corpus or a model.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// A parameter is out of range.
    #[error("invalid parameter: {0}")]
    Param(String),
    /// A document refers to a word id outside the vocabulary.
    #[error("document {doc} has word id {id}, outside a vocabulary of {vocab}")]
    WordId {
        /// The document's index.
        doc: usize,
        /// The offending id.
        id: usize,
        /// The vocabulary's size.
        vocab: usize,
    },
}

/// This crate's result type.
pub type Result<T> = std::result::Result<T, Error>;

/// Tokenised documents, as vocabulary ids, with the vocabulary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Corpus {
    docs: Vec<Vec<u32>>,
    vocab: Vec<String>,
}

impl Corpus {
    /// From documents as word lists. The vocabulary is every distinct word, sorted (as
    /// scikit-learn's CountVectorizer orders it). No tokenising, lowercasing or
    /// stop-word removal happens here.
    pub fn from_tokens<D, S>(docs: &[D]) -> Corpus
    where
        D: AsRef<[S]>,
        S: AsRef<str>,
    {
        let words: BTreeSet<&str> = docs.iter().flat_map(|d| d.as_ref().iter().map(AsRef::as_ref)).collect();
        let index: BTreeMap<&str, u32> = words.iter().enumerate().map(|(i, &w)| (w, i as u32)).collect();
        let ids = docs.iter().map(|d| d.as_ref().iter().map(|w| index[w.as_ref()]).collect()).collect();
        Corpus { docs: ids, vocab: words.into_iter().map(str::to_owned).collect() }
    }

    /// From documents as ids into `vocabulary`. Words in the vocabulary that no
    /// document uses still count towards its size `V` (in the `V eta` smoothing).
    pub fn from_ids(docs: Vec<Vec<usize>>, vocabulary: Vec<String>) -> Result<Corpus> {
        let v = vocabulary.len();
        if v > u32::MAX as usize {
            return Err(Error::Param(format!("a vocabulary of {v} words is too large")));
        }
        let mut ids = Vec::with_capacity(docs.len());
        for (d, doc) in docs.into_iter().enumerate() {
            if let Some(&id) = doc.iter().find(|&&id| id >= v) {
                return Err(Error::WordId { doc: d, id, vocab: v });
            }
            ids.push(doc.into_iter().map(|id| id as u32).collect());
        }
        Ok(Corpus { docs: ids, vocab: vocabulary })
    }

    /// Number of documents.
    pub fn num_docs(&self) -> usize {
        self.docs.len()
    }

    /// Number of words in the vocabulary.
    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    /// Total number of word tokens over all documents.
    pub fn num_tokens(&self) -> usize {
        self.docs.iter().map(Vec::len).sum()
    }

    /// The documents, as vocabulary ids.
    pub fn ids(&self) -> &[Vec<u32>] {
        &self.docs
    }

    /// The vocabulary, indexed by word id.
    pub fn vocabulary(&self) -> &[String] {
        &self.vocab
    }
}

/// The Dirichlet prior over a document's levels, as tomotopy's `alpha`: one value
/// for every level, or one per level.
#[derive(Clone, Debug, PartialEq)]
pub enum Alpha {
    /// The same value at every level.
    Symmetric(f64),
    /// One value per level, root first; must have `depth` entries.
    PerLevel(Vec<f64>),
}

impl Alpha {
    /// The value at each of `depth` levels.
    pub fn per_level(&self, depth: usize) -> Vec<f64> {
        match self {
            Alpha::Symmetric(a) => vec![*a; depth],
            Alpha::PerLevel(a) => a.clone(),
        }
    }
}

impl From<f64> for Alpha {
    fn from(a: f64) -> Alpha {
        Alpha::Symmetric(a)
    }
}

impl From<Vec<f64>> for Alpha {
    fn from(a: Vec<f64>) -> Alpha {
        Alpha::PerLevel(a)
    }
}

/// hLDA's parameters, named and defaulted as tomotopy's `HLDAModel`, plus the seed and
/// the number of Gibbs sweeps.
#[derive(Clone, Debug, PartialEq)]
pub struct HldaParams {
    /// Levels per path, root included (tomotopy: 2 to 32767, default 2).
    pub depth: usize,
    /// The Dirichlet prior over each document's levels (default 0.1 at every level).
    pub alpha: Alpha,
    /// The symmetric Dirichlet prior over each node's words (default 0.01). Smaller
    /// values favour sparser topics, and so more of them.
    pub eta: f64,
    /// The nested CRP's concentration (default 0.1): how readily a document opens a
    /// new branch rather than following others.
    pub gamma: f64,
    /// Seeds the sampler; a seed reproduces a run exactly (default 0).
    pub seed: u64,
    /// Gibbs sweeps [`Hlda::fit`] runs (default 1000).
    pub iterations: usize,
    /// How the initial state is drawn (default [`Init::DocFrequency`]).
    pub init: Init,
    /// Whether each sweep adds Metropolis-Hastings moves beyond the paper's Gibbs
    /// steps, each of which leaves the posterior unchanged: a document's path and
    /// levels together, and a word's tokens swapped between a node and its parent
    /// (default true; see the crate docs). False gives the paper's (and tomotopy's)
    /// sampler.
    pub extra_moves: bool,
}

/// How the sampler draws its initial state. Either way the documents are seated one
/// at a time, in order, each given the documents seated before it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Init {
    /// Each word's level uniformly at random, then each document's path from the
    /// paper's full conditional given those levels (tomotopy's initialisation).
    Random,
    /// Each document's path and levels together from the joint move's proposal: a
    /// path scored with the levels summed out, then levels drawn along it word by
    /// word. A document then starts on a path that fits its words, whatever their
    /// levels would have been.
    Sequential,
    /// Each word type one starting level, by the number of documents it occurs in:
    /// the most widespread types at the root, each level taking its prior share of
    /// the words; then each document's path from the paper's full conditional. The
    /// model puts widely shared words near the root, so this starts word types where
    /// they will mostly end up. Without it (`Random`, `Sequential`) the first
    /// documents scatter each word type over random levels, every later document
    /// follows, and no move of one document or one word undoes it: on planted
    /// three-level trees neither recovers the tree, while this does in 39 of 40 runs.
    #[default]
    DocFrequency,
}

impl Default for HldaParams {
    fn default() -> HldaParams {
        HldaParams {
            depth: 2,
            alpha: Alpha::Symmetric(0.1),
            eta: 0.01,
            gamma: 0.1,
            seed: 0,
            iterations: 1000,
            init: Init::default(),
            extra_moves: true,
        }
    }
}

impl HldaParams {
    /// Check every parameter is in range.
    pub fn validate(&self) -> Result<()> {
        if !(2..=32767).contains(&self.depth) {
            return Err(Error::Param(format!("depth must be between 2 and 32767, not {}", self.depth)));
        }
        let alpha = self.alpha.per_level(self.depth);
        if alpha.len() != self.depth {
            return Err(Error::Param(format!("alpha has {} values for depth {}", alpha.len(), self.depth)));
        }
        if let Some(a) = alpha.iter().find(|a| !(a.is_finite() && **a > 0.0)) {
            return Err(Error::Param(format!("alpha must be positive and finite, not {a}")));
        }
        for (name, v) in [("eta", self.eta), ("gamma", self.gamma)] {
            if !(v.is_finite() && v > 0.0) {
                return Err(Error::Param(format!("{name} must be positive and finite, not {v}")));
            }
        }
        Ok(())
    }
}

/// The log joint probability `ln p(w, z, c | alpha, eta, gamma)` of a sampler state,
/// with the node topics and document level proportions integrated out, by factor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LogLikelihood {
    /// `ln p(c | gamma)`: the nested CRP probability of the documents' paths.
    pub paths: f64,
    /// `ln p(z | alpha)`: the Dirichlet-multinomial probability of the word levels.
    pub levels: f64,
    /// `ln p(w | z, c, eta)`: the Dirichlet-multinomial probability of the words given
    /// their nodes.
    pub words: f64,
}

impl LogLikelihood {
    /// The sum of the three factors.
    pub fn total(&self) -> f64 {
        self.paths + self.levels + self.words
    }
}
