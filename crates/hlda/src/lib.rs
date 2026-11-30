//! Hierarchical LDA (hLDA): topics arranged in a tree, learned from which words occur
//! together.
//!
//! The model is Blei, Griffiths & Jordan, "The nested Chinese restaurant process and
//! Bayesian nonparametric inference of topic hierarchies" (JACM 57(2), 2010), fitted by
//! the paper's collapsed Gibbs sampler, with the parameters and defaults of tomotopy's
//! `HLDAModel`. Each document follows one path from the root of a tree to a leaf, and
//! each of its words comes from one topic on that path, so words shared by many
//! documents settle near the root and specific ones in the leaves. The tree's width is
//! learned; its depth is fixed.
//!
//! # Example
//!
//! ```
//! use hlda::{Corpus, Hlda, HldaParams};
//!
//! // Tokenised documents with stop words removed: two themes, and words they all use.
//! let docs = vec![
//!     vec!["game", "team", "goal", "season", "coach", "week", "people", "good"],
//!     vec!["team", "goal", "score", "coach", "fans", "time", "people", "good"],
//!     vec!["game", "score", "fans", "season", "team", "week", "time", "people"],
//!     vec!["bread", "flour", "oven", "yeast", "dough", "week", "people", "good"],
//!     vec!["bread", "dough", "bake", "oven", "crust", "time", "people", "good"],
//!     vec!["bake", "yeast", "flour", "crust", "bread", "week", "time", "people"],
//! ];
//! let corpus = Corpus::from_tokens(&docs);
//! // A root and a level of leaves. A corpus this small needs alpha above tomotopy's
//! // 0.1, or the sampler may keep every document on one path (see Tuning).
//! let params = HldaParams {
//!     depth: 2,
//!     alpha: 1.0.into(),
//!     iterations: 200,
//!     seed: 2,
//!     ..HldaParams::default()
//! };
//! let model = Hlda::fit(&corpus, &params)?;
//!
//! // One node a line, `#id (words, documents) : top words`:
//! // | #0 (21, 6) : people time week good coach
//! // |   #1 (14, 3) : team fans game goal score
//! // |   #2 (13, 3) : bread bake crust dough flour
//! print!("{model}");
//!
//! // Each document's path runs from the root (node 0) to a leaf.
//! assert_eq!(model.doc_path(0)[0], 0);
//! for leaf in model.leaves() {
//!     let docs: Vec<usize> = model.node_docs(leaf.id).collect();
//!     let words: Vec<&str> = model.top_words(leaf.id, 3).into_iter().map(|(w, _)| w).collect();
//!     println!("leaf {}: documents {docs:?}, words {words:?}", leaf.id);
//! }
//! # Ok::<(), hlda::Error>(())
//! ```
//!
//! [`Hlda::fit`] runs every sweep and returns the final state; [`HldaSampler`] runs
//! them one at a time, for watching convergence or stopping early.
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
//! # Parameters
//!
//! [`HldaParams`] holds them, with tomotopy's defaults:
//!
//! | parameter | default | what it does |
//! |---|---|---|
//! | `depth` | 2 | levels per path, root included; 3 gives root, branches and leaves |
//! | `alpha` | 0.1 | Dirichlet prior over a document's levels; larger spreads each document's words more evenly over its path, which a small corpus needs ([`Alpha`]: one value, or one per level) |
//! | `eta` | 0.01 | Dirichlet prior over each topic's words; **sets the size of the tree** (see Tuning) |
//! | `gamma` | 0.1 | nested CRP concentration: the prior weight of opening a new branch |
//! | `iterations` | 1000 | Gibbs sweeps [`Hlda::fit`] runs |
//! | `seed` | 0 | a seed reproduces a run exactly (tomotopy draws one at random) |
//! | `init` | [`Init::DocFrequency`] | how the first state is drawn |
//! | `extra_moves` | false | two extra Metropolis-Hastings moves per sweep (see below) |
//!
//! # Reading the tree
//!
//! - **Nodes.** [`Hlda::nodes`] lists every node ([`TopicNode`]) in depth-first order
//!   from the root (id 0), children with more documents first, so a node's subtree
//!   follows it. Each node has its parent, children, level (0 for the root,
//!   `depth - 1` for leaves), its number of documents (a node's is the sum of its
//!   children's) and its word counts. [`Hlda::nodes_at`] gives one level,
//!   [`Hlda::leaves`] the last.
//! - **Documents.** [`Hlda::doc_path`] is a document's node at each level;
//!   [`Hlda::node_docs`] the documents through a node. A document's words are split
//!   over its path: [`Hlda::doc_levels`] gives each word's level and
//!   [`Hlda::doc_topics`] its node. A document belongs to every node on its path, not
//!   just its leaf; how much of it each node explains is the share of its words at
//!   that level.
//! - **Words.** [`Hlda::top_words`] ranks a node's words by how many of its tokens
//!   are assigned there, with the probability the node's smoothed topic gives them.
//!   The root collects the words every document uses, so remove stop words before
//!   fitting, or the root is all `the` and `of`; even then it holds the corpus's
//!   generic words (on 20 Newsgroups: `just dont like people know think`).
//! - **Printout.** [`Hlda::tree`] (and `Display`, with five words) prints one node a
//!   line, indented two spaces a level, as `#id (words, documents) : top words`, the
//!   way tomotopy's `summary()` does.
//! - **Convergence.** [`Hlda::log_likelihood`] is the log joint after the start and
//!   after each sweep. It rises quickly, then drifts as documents move between
//!   branches; compare runs of one setting by it, but not runs with different
//!   parameters, which are different models.
//!
//! # Tuning: `eta` sets the size of the tree, `alpha` matters on small corpora
//!
//! In short: choose `eta` for the number of branches you want; on a corpus of a few
//! dozen documents raise `alpha` to 0.5 or 1; leave `gamma` alone.
//!
//! On a sample of 20 Newsgroups (2,867 posts, about 150 per group; 156,211 tokens
//! over 6,906 words after stop-word removal, about 54 a post), depth 3, `alpha` 0.1,
//! 500 sweeps, seed 0, one run each:
//!
//! | `eta` | `gamma` | branches | posts in the largest | leaves | posts per leaf (median) |
//! |---|---|---|---|---|---|
//! | 0.01 (default) | 0.1 (default) | 131 | 265 | 687 | 3 |
//! | 0.02 | 0.1 | 52 | 1,018 | 444 | 5 |
//! | 0.05 | 0.1 | 18 | 1,223 | 236 | 9 |
//! | 0.1 | 0.1 | 8 | 1,976 | 125 | 17 |
//! | 0.2 | 0.1 | 4 | 2,560 | 56 | 33 |
//! | 0.5 | 0.1 | 3 | 2,404 | 21 | 65 |
//! | 0.01 | 0.001 | 126 | 302 | 543 | 4 |
//! | 0.01 | 1 | 109 | 643 | 831 | 2 |
//! | 0.01 | 10 | 133 | 448 | 1,203 | 1 |
//! | 0.01 | 100 | 180 | 619 | 1,631 | 1 |
//! | 0.5 | 10 | 10 | 2,732 | 66 | 3 |
//!
//! - **`eta` first.** A small `eta` lets each topic be sharp, so a few documents
//!   sharing a few specific words are better explained by a new node of their own
//!   than by an existing one: tomotopy's default 0.01 split the posts into 131
//!   branches (30 of them with 5 posts or fewer) and 687 leaves. Each doubling of
//!   `eta` cut the branches by a factor of 2 to 2.5, down to 3 at 0.5, where one
//!   branch of generic words held 2,404 of the 2,867 posts. Between those, 0.05 and
//!   0.1 gave 18 and 8 branches, the closest to the data's 20 groups and 6 families,
//!   though with one catch-all branch taking 43% and 69% of the posts. At 0.05 the
//!   largest branches were computing questions (1,223 posts), religion (715), sports
//!   (308) and science (270), then Waco, Armenia, and cars and motorcycles. Start
//!   near `eta` = 0.05 for documents of tens of words and a vocabulary of thousands,
//!   and move it by factors of two until the branches are the size you want; larger
//!   values gather more of the corpus into the catch-all branch.
//! - **`gamma` barely matters.** A document's words move its path's log probability
//!   by hundreds of nats, `gamma` by `ln gamma` per new node, so the words decide.
//!   Over five orders of magnitude (0.001 to 100) the branches stayed between 109
//!   and 180, and raising `gamma` from 0.1 to 10 at `eta` 0.5 added seven branches of
//!   1 or 2 posts each. What `gamma` does change is the leaves, where a document has
//!   few words to go on: at 10 and above, half the leaves hold a single post. Leave
//!   it at 0.1 or lower.
//! - **`alpha` matters on small corpora.** tomotopy's 0.1 lets a document put nearly
//!   all its words at one level, so levels can stand in for branches: the sampler may
//!   keep every document on one path, with one theme at the root, another below it,
//!   and the shared words split between them. On the six documents of the example
//!   above, at depth 2, `alpha` 0.1 split the two themes into two leaves on 148 of 200
//!   seeds, 0.5 on 198 and 1 on 199; with `eta` 0.05, on 23, 162 and 183. On 30
//!   generated documents in three themes with `eta` 0.05, `alpha` 0.1 found the
//!   themes on 3 of 50 seeds, 0.5 and 1 on 49 and 50. So for a corpus of a few dozen documents,
//!   set `alpha` to 0.5 or 1 before touching `eta`. On larger corpora it changed
//!   little: on 20 Newsgroups, 141 branches at the default `eta` (against 131), 17 or
//!   18 at 0.05 and 8 at 0.1, with the same root and largest branches as with `alpha`
//!   0.1; on the 240 sentences of the meanings
//!   corpus (below), 35 to 45 branches over four seeds against 37 to 39, the root
//!   taking 10% to 14% of the words rather than 5% to 7%.
//! - **Cost.** A sweep scores every path for every document, so its cost grows with
//!   tokens × nodes: 500 sweeps took 161 s at the default `eta` and 5.8 s at 0.5 (on
//!   an Apple-silicon Mac, release build).
//! - **`depth`.** 3 (root, branches, leaves) is the usual choice; each extra level
//!   multiplies the nodes, and with short documents the deeper levels get few words
//!   each.
//! - **Sweeps and seeds.** On the sample above the log likelihood changed by less
//!   than 0.2% between sweeps 250 and 500. Different seeds give different trees; fit
//!   a few and compare.
//! - **Short documents.** hLDA has only co-occurrence to go on. On sentences of five
//!   or so content words (the meanings corpus below) each branch gathers the few
//!   documents sharing a word or two, and a sentence and its paraphrase, which share
//!   none, are split up.
//!
//! On the same sample, judged against the newsgroups, hLDA's trees are well below
//! the hierarchy BERTopic builds from document embeddings (dendrogram purity over
//! the 20 groups 0.11 at the default `eta` and 0.16 at 0.5, against about 0.40 for
//! BERTopic's, with chance at 0.05). Its default branches are topical (sports, disk
//! drives, religion, for sale, encryption, the Middle East) but small.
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
//! - **Extra moves** (`extra_moves`, off by default). Two optional
//!   Metropolis-Hastings moves that keep the exact posterior: a document's path and
//!   levels proposed together, and a word's tokens swapped between a node's level
//!   and the next, over all the node's documents at once. On planted three-level
//!   trees (20 seeds each of a 2x2 and a 3x3 tree, 200 sweeps, document-frequency
//!   start) they recovered no more trees than the paper's sampler alone (20/20 and
//!   19/20 both ways) and made sweeps about five times slower; they do pull back word
//!   types stuck at the wrong level as a group, which narrows the gap to the planted
//!   state's log joint on some seeds.
//! - **Log likelihood.** [`Hlda::log_likelihood`] is the log joint `ln p(w, z, c)`
//!   with topics and level proportions integrated out ([`LogLikelihood`]). Its words
//!   and levels terms are tomotopy's; its path term is the exact nCRP probability of
//!   the tree (a CRP over each internal node's documents), where tomotopy multiplies
//!   each document's current `m_child / (m_parent + gamma)` ratios.
//! - **Top words** ([`Hlda::top_words`]) are ranked by count, ties by vocabulary id
//!   (alphabetical for [`Corpus::from_tokens`]), and only words with a nonzero count
//!   are listed.
//! - **The final state**, not the most probable one seen, is what is returned.
//! - **Not included:** inferring paths for new documents (tomotopy's `infer`),
//!   tokenising, and tomotopy's `min_cf`/`min_df`/`rm_top` vocabulary filters: build
//!   the [`Corpus`] from tokens you have already cleaned.
//!
//! # Checks
//!
//! The crate's tests enumerate every state (paths and word levels) of corpora small
//! enough to list, compute the exact posterior from the model's definition, and check
//! that the sampler, with and without the extra moves, visits states in proportion to
//! it. They also plant three-level trees and check the sampler recovers them (a 2x2
//! tree, and a 3x3 tree on 19 of 20 seeds), that a seed reproduces a run exactly,
//! and that the counts stay consistent with the assignments after every sweep.
//!
//! **The meanings corpus.** The repository's `meanings` example fits a depth-3 tree
//! with the defaults (1000 sweeps) to 240 sentences in 12 topics, half of them
//! paraphrases of the other half, tokenised as scikit-learn's `CountVectorizer`
//! does with English stop words removed: 1,194 tokens over 920 words, five per
//! document, most used once. A sweep takes 0.59 ms (release build). The tree has
//! 39 branches and 73 leaves; the root takes the few words several documents share,
//! and each branch the few documents sharing a word or two:
//!
//! ```text
//! | #0 (79, 240) : year night packed couldn kids
//! |   #1 (24, 15) : money buy house parents week
//! |     #2 (18, 5) : sea annually beautiful distances enormous
//! |     #3 (12, 5) : better camera doctor faster guitar
//! |   #7 (16, 15) : pass steep arithmetic climbed cyclists
//! |     #8 (18, 6) : bangs chronologically code day delivered
//! ...
//! ```
//!
//! After stop-word removal only 2 of the 120 sentence/paraphrase pairs share a
//! word, and the tree keeps the pairs apart: over seeds 0 to 3, 0 to 2 pairs share a
//! leaf and 0 to 5 a branch, against 1.7 and 3.5 for documents paired at random.
//!
//! # Features
//!
//! - `serde`: `Serialize` and `Deserialize` for [`Hlda`] (save a fitted model and
//!   load it back; loading checks the parts are consistent) and for [`HldaParams`],
//!   [`Alpha`], [`Init`], [`TopicNode`] and [`LogLikelihood`]. `HldaParams` fills
//!   missing fields with the defaults, and `Alpha` reads a number or a list.

#![warn(missing_docs)]

mod model;
mod rng;
mod sampler;

use std::collections::{BTreeMap, BTreeSet};

pub use model::{Hlda, TopicNode};
pub use sampler::HldaSampler;

/// What can go wrong building a corpus or a model.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// A parameter is out of range, or the corpus has an empty vocabulary.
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
///
/// hLDA works on the tokens it is given: tokenise, lowercase and remove stop words
/// first (the root topic otherwise fills with them). Word ids are stored as `u32`.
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
    /// Fails if an id is outside the vocabulary or the vocabulary has more than
    /// `u32::MAX` words.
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
/// for every level, or one per level. Larger values spread each document's words
/// more evenly over its path; per-level values tilt the prior towards some levels
/// (a larger first value, say, sends more words to the root).
///
/// Converts from `f64` and `Vec<f64>`, so `alpha: 0.1.into()` and
/// `alpha: vec![0.5, 0.1, 0.1].into()` both work. With the `serde` feature it reads
/// and writes as a number or a list.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(untagged))]
pub enum Alpha {
    /// The same value at every level.
    Symmetric(f64),
    /// One value per level, root first; must have `depth` entries.
    PerLevel(Vec<f64>),
}

impl Alpha {
    /// The value at each of `depth` levels (for `PerLevel`, its values as given,
    /// whatever `depth` is; [`HldaParams::validate`] checks the length).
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
/// the number of Gibbs sweeps. See the crate docs for what each does and how to tune
/// them; set the ones you need and take the rest from the defaults:
///
/// ```
/// use hlda::HldaParams;
///
/// let params = HldaParams { depth: 3, eta: 0.05, ..HldaParams::default() };
/// assert!(params.validate().is_ok());
/// ```
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct HldaParams {
    /// Levels per path, root included (tomotopy: 2 to 32767, default 2).
    pub depth: usize,
    /// The Dirichlet prior over each document's levels (default 0.1 at every level).
    pub alpha: Alpha,
    /// The symmetric Dirichlet prior over each node's words (default 0.01). Smaller
    /// values favour sharper topics, and so more of them: this sets the tree's size
    /// more than anything else.
    pub eta: f64,
    /// The nested CRP's concentration (default 0.1): how readily a document opens a
    /// new branch rather than following others. Its effect is mostly on the leaves.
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
    /// (default false, the paper's and tomotopy's sampler; see the crate docs).
    pub extra_moves: bool,
}

/// How the sampler draws its initial state. Either way the documents are seated one
/// at a time, in order, each given the documents seated before it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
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
            extra_moves: false,
        }
    }
}

impl HldaParams {
    /// Check every parameter is in range: `depth` 2 to 32767, `alpha` one positive
    /// value or `depth` of them, `eta` and `gamma` positive and finite.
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
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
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

/// The README's example, run as a doctest.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;
