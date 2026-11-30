//! The sampler: the tree of restaurants, each document's path, each word's level,
//! the counts that tie them together, and the moves that resample them.

use crate::model::{Hlda, TopicNode};
use crate::rng::Rng;
use crate::{Corpus, Error, HldaParams, Init, LogLikelihood, Result};

const NONE: u32 = u32::MAX;

/// Up to this many factors, `ln Γ(x + c) - ln Γ(x)` is summed as `Σ ln(x + j)`, which is
/// exact and cheaper than two log-gammas; above it, the log-gammas are cheaper.
const RISING_DIRECT: u32 = 16;

/// `ln Γ(x + c) - ln Γ(x)`, the log of the rising factorial `x (x + 1) ... (x + c - 1)`.
fn ln_rising(x: f64, c: u32) -> f64 {
    match c {
        0 => 0.0,
        1 => x.ln(),
        c if c <= RISING_DIRECT => (0..c).map(|j| (x + f64::from(j)).ln()).sum(),
        c => libm::lgamma(x + f64::from(c)) - libm::lgamma(x),
    }
}

/// One restaurant (topic) in the tree.
#[derive(Clone)]
struct Node {
    parent: u32,
    children: Vec<u32>,
    level: u32,
    /// Documents whose path passes through this node.
    customers: u32,
    /// Words assigned to this node (the sum of `counts`).
    total: u32,
    /// Words assigned to this node, by vocabulary id.
    counts: Vec<u32>,
    alive: bool,
}

/// A path for a document not in the tree: the existing path ending at leaf `node`
/// (`branch` false), or the existing path down to internal `node` and new nodes from
/// there to the leaf level (`branch` true).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Target {
    node: u32,
    branch: bool,
}

/// What [`HldaSampler::seat`] does with the document's word levels.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Levels {
    /// Keep them.
    Keep,
    /// Keep them, and score them (see `seat`).
    Replay,
    /// Draw new ones, one word at a time, and score them.
    Sample,
}

/// Scratch space reused across documents, to avoid reallocating.
#[derive(Clone, Default)]
struct Scratch {
    /// For each level, the document's words at that level as (word, count), sorted.
    level_words: Vec<Vec<(u32, u32)>>,
    /// For each level, how many of the document's words are at it.
    level_totals: Vec<u32>,
    /// `new_below[l]`: log likelihood of the document's words at levels `l..depth`
    /// under brand-new (empty) nodes.
    new_below: Vec<f64>,
    /// Every path the document could take, with a log score for each.
    candidates: Vec<(Target, f64)>,
    /// For the joint move: each candidate's log nCRP prior.
    priors: Vec<f64>,
    /// For the joint move: per level, per word, the running level-mixture
    /// probability of the word along the path being scored.
    mix: Vec<f64>,
    stack: Vec<(u32, f64)>,
    weights: Vec<f64>,
    level_weights: Vec<f64>,
}

/// An hLDA sampler in progress: build it with [`HldaSampler::new`] (which draws the
/// initial state), call [`sweep`](HldaSampler::sweep) for each iteration, and read
/// out the fitted model with [`model`](HldaSampler::model) or
/// [`into_model`](HldaSampler::into_model). [`Hlda::fit`] does all of that; the
/// sampler is for watching the log likelihood, stopping early, or taking snapshots.
/// `params.iterations` is ignored: you run the sweeps.
///
/// ```
/// use hlda::{Corpus, HldaParams, HldaSampler};
///
/// let docs = vec![vec!["goal", "team"], vec!["team", "score"], vec!["bread", "bake"]];
/// let corpus = Corpus::from_tokens(&docs);
/// let mut sampler = HldaSampler::new(&corpus, &HldaParams { depth: 3, ..HldaParams::default() })?;
/// for _ in 0..200 {
///     sampler.sweep();
///     if sampler.sweeps() % 50 == 0 {
///         let ll = sampler.log_likelihood();
///         println!("sweep {}: log likelihood {:.1}", sampler.sweeps(), ll[ll.len() - 1]);
///     }
/// }
/// let snapshot = sampler.model(); // the tree so far; the sampler can go on
/// sampler.sweep();
/// let model = sampler.into_model();
/// assert_eq!(snapshot.log_likelihood().len(), 201); // the start, then each sweep
/// assert_eq!(model.log_likelihood().len(), 202);
/// # Ok::<(), hlda::Error>(())
/// ```
#[derive(Clone)]
pub struct HldaSampler {
    params: HldaParams,
    depth: usize,
    alpha: Vec<f64>,
    alpha_sum: f64,
    eta: f64,
    /// `V * eta`.
    eta_v: f64,
    gamma: f64,
    ln_gamma: f64,
    vocab: Vec<String>,
    docs: Vec<Vec<u32>>,
    nodes: Vec<Node>,
    free: Vec<u32>,
    /// Each document's path: the node at each level, root first.
    paths: Vec<Vec<u32>>,
    /// Each word's level on its document's path.
    levels: Vec<Vec<u32>>,
    /// For each document, how many of its words are at each level.
    doc_level_counts: Vec<Vec<u32>>,
    rng: Rng,
    log_likelihood: Vec<f64>,
    sweeps: usize,
    joint_proposed: u64,
    joint_accepted: u64,
    scratch: Scratch,
}

/// The log likelihood of a document's words at one level, `words`/`total`, under
/// `node`: the ratio of Dirichlet-multinomial normalisers with and without them.
fn word_term(node: &Node, words: &[(u32, u32)], total: u32, eta: f64, eta_v: f64) -> f64 {
    if total == 0 {
        return 0.0;
    }
    let mut s = -ln_rising(f64::from(node.total) + eta_v, total);
    for &(w, c) in words {
        s += ln_rising(f64::from(node.counts[w as usize]) + eta, c);
    }
    s
}

/// The same for a node that does not exist yet (all counts zero).
fn new_word_term(words: &[(u32, u32)], total: u32, eta: f64, eta_v: f64) -> f64 {
    if total == 0 {
        return 0.0;
    }
    let mut s = -ln_rising(eta_v, total);
    for &(_, c) in words {
        s += ln_rising(eta, c);
    }
    s
}

/// The log-sum-exp of `scores`, and `weights` set to `exp(score - max)`; returns
/// (log normaliser, sum of weights).
fn softmax(scores: impl Iterator<Item = f64> + Clone, weights: &mut Vec<f64>) -> (f64, f64) {
    let max = scores.clone().fold(f64::NEG_INFINITY, f64::max);
    weights.clear();
    weights.extend(scores.map(|s| (s - max).exp()));
    let total: f64 = weights.iter().sum();
    (max + total.ln(), total)
}

impl HldaSampler {
    /// Check the parameters and draw the initial state (see [`Init`]).
    pub fn new(corpus: &Corpus, params: &HldaParams) -> Result<HldaSampler> {
        params.validate()?;
        let depth = params.depth;
        let alpha = params.alpha.per_level(depth);
        let v = corpus.vocab_size();
        if v == 0 {
            return Err(Error::Param("the corpus has an empty vocabulary".into()));
        }
        let eta = params.eta;
        let n_docs = corpus.num_docs();
        let mut s = HldaSampler {
            params: params.clone(),
            depth,
            alpha_sum: alpha.iter().sum(),
            alpha,
            eta,
            eta_v: v as f64 * eta,
            gamma: params.gamma,
            ln_gamma: params.gamma.ln(),
            vocab: corpus.vocabulary().to_vec(),
            docs: corpus.ids().to_vec(),
            nodes: Vec::new(),
            free: Vec::new(),
            paths: vec![Vec::new(); n_docs],
            levels: corpus.ids().iter().map(|d| vec![0; d.len()]).collect(),
            doc_level_counts: vec![vec![0; depth]; n_docs],
            rng: Rng::new(params.seed),
            log_likelihood: Vec::new(),
            sweeps: 0,
            joint_proposed: 0,
            joint_accepted: 0,
            scratch: Scratch {
                level_words: vec![Vec::new(); depth],
                level_totals: vec![0; depth],
                new_below: vec![0.0; depth + 1],
                level_weights: vec![0.0; depth],
                ..Scratch::default()
            },
        };
        let root = s.alloc_node(NONE, 0);
        debug_assert_eq!(root, 0);
        match params.init {
            Init::Random => {
                for d in 0..n_docs {
                    s.random_levels(d);
                    s.gibbs_path(d);
                }
            }
            Init::DocFrequency => {
                let level_of = s.levels_by_doc_frequency();
                for d in 0..n_docs {
                    let counts = &mut s.doc_level_counts[d];
                    for (l, &w) in s.levels[d].iter_mut().zip(&s.docs[d]) {
                        *l = level_of[w as usize];
                        counts[*l as usize] += 1;
                    }
                    s.gibbs_path(d);
                }
            }
            Init::Sequential => {
                for d in 0..n_docs {
                    s.score_paths_marginal(d);
                    let sc = &mut s.scratch;
                    let (_, total) = softmax(sc.candidates.iter().map(|c| c.1), &mut sc.weights);
                    let target = sc.candidates[s.rng.categorical(&sc.weights, total)].0;
                    s.seat(d, target, Levels::Sample);
                }
            }
        }
        s.log_likelihood.push(s.log_likelihood_parts().total());
        #[cfg(debug_assertions)]
        s.validate().expect("hlda: counts inconsistent after initialisation");
        Ok(s)
    }

    /// One sweep: for each document in order, the paper's two Gibbs steps (its path
    /// given its words' levels, then each word's level given the path) and, if
    /// `params.extra_moves`, a Metropolis-Hastings move on its path and levels
    /// together; then, if `params.extra_moves`, a word-level swap for every word at
    /// every node. Records the log likelihood afterwards. In debug builds, checks
    /// every count against the assignments after the sweep ([`validate`](Self::validate),
    /// which costs about nodes × vocabulary).
    pub fn sweep(&mut self) {
        for d in 0..self.docs.len() {
            self.remove_doc(d);
            self.gibbs_path(d);
            self.sample_levels(d);
            if self.params.extra_moves {
                self.joint_move(d);
            }
        }
        if self.params.extra_moves {
            self.word_swaps();
        }
        self.sweeps += 1;
        self.log_likelihood.push(self.log_likelihood_parts().total());
        #[cfg(debug_assertions)]
        self.validate().expect("hlda: counts inconsistent after a sweep");
    }

    /// The parameters the sampler was built with.
    pub fn params(&self) -> &HldaParams {
        &self.params
    }

    /// How many sweeps have run.
    pub fn sweeps(&self) -> usize {
        self.sweeps
    }

    /// The fraction of joint path-and-levels moves accepted so far (0 if none).
    pub fn joint_acceptance(&self) -> f64 {
        if self.joint_proposed == 0 { 0.0 } else { self.joint_accepted as f64 / self.joint_proposed as f64 }
    }

    /// The total log likelihood after initialisation (entry 0) and after each sweep.
    pub fn log_likelihood(&self) -> &[f64] {
        &self.log_likelihood
    }

    /// The current state's log joint probability, by factor.
    pub fn log_likelihood_parts(&self) -> LogLikelihood {
        let lg = libm::lgamma;
        let mut paths = 0.0;
        let mut words = 0.0;
        let lg_eta = lg(self.eta);
        let lg_eta_v = lg(self.eta_v);
        let lg_gamma = lg(self.gamma);
        for node in self.nodes.iter().filter(|n| n.alive && n.customers > 0) {
            if (node.level as usize) + 1 < self.depth {
                // The CRP over this node's documents, seated at its children.
                paths += node.children.len() as f64 * self.ln_gamma + lg_gamma
                    - lg(f64::from(node.customers) + self.gamma);
                for &c in &node.children {
                    paths += lg(f64::from(self.nodes[c as usize].customers));
                }
            }
            words += lg_eta_v - lg(f64::from(node.total) + self.eta_v);
            for &c in node.counts.iter().filter(|&&c| c > 0) {
                words += lg(f64::from(c) + self.eta) - lg_eta;
            }
        }
        let lg_alpha: Vec<f64> = self.alpha.iter().map(|&a| lg(a)).collect();
        let lg_alpha_sum = lg(self.alpha_sum);
        let mut levels = 0.0;
        for (d, counts) in self.doc_level_counts.iter().enumerate() {
            levels += lg_alpha_sum - lg(self.docs[d].len() as f64 + self.alpha_sum);
            for (l, &c) in counts.iter().enumerate() {
                if c > 0 {
                    levels += lg(f64::from(c) + self.alpha[l]) - lg_alpha[l];
                }
            }
        }
        LogLikelihood { paths, levels, words }
    }

    fn alloc_node(&mut self, parent: u32, level: u32) -> u32 {
        let id = match self.free.pop() {
            Some(id) => {
                let n = &mut self.nodes[id as usize];
                debug_assert!(n.total == 0 && n.counts.iter().all(|&c| c == 0));
                n.parent = parent;
                n.level = level;
                n.customers = 0;
                n.alive = true;
                id
            }
            None => {
                self.nodes.push(Node {
                    parent,
                    children: Vec::new(),
                    level,
                    customers: 0,
                    total: 0,
                    counts: vec![0; self.vocab.len()],
                    alive: true,
                });
                (self.nodes.len() - 1) as u32
            }
        };
        if parent != NONE {
            self.nodes[parent as usize].children.push(id);
        }
        id
    }

    fn free_node(&mut self, id: u32) {
        let parent = {
            let n = &mut self.nodes[id as usize];
            debug_assert!(n.children.is_empty() && n.customers == 0 && n.total == 0);
            n.alive = false;
            n.parent
        };
        if parent != NONE {
            self.nodes[parent as usize].children.retain(|&c| c != id);
        }
        self.free.push(id);
    }

    /// A starting level for every word type: the types ranked by the number of
    /// documents they occur in (ties in random order), then dealt to the levels from
    /// the root down so that each level gets its prior share `alpha_l / Σ alpha` of
    /// the corpus's words.
    fn levels_by_doc_frequency(&mut self) -> Vec<u32> {
        let v = self.vocab.len();
        let mut df = vec![0u32; v];
        let mut tokens = vec![0u64; v];
        let mut seen = vec![usize::MAX; v];
        for (d, doc) in self.docs.iter().enumerate() {
            for &w in doc {
                tokens[w as usize] += 1;
                if seen[w as usize] != d {
                    seen[w as usize] = d;
                    df[w as usize] += 1;
                }
            }
        }
        let mut order: Vec<(std::cmp::Reverse<u32>, u64, u32)> =
            (0..v).map(|w| (std::cmp::Reverse(df[w]), self.rng.next_u64(), w as u32)).collect();
        order.sort_unstable();
        let total = tokens.iter().sum::<u64>() as f64;
        let mut level_of = vec![0u32; v];
        let (mut level, mut done, mut share) = (0usize, 0.0, self.alpha[0] / self.alpha_sum);
        for (_, _, w) in order {
            // Move down a level once this one has its share (the last takes the rest).
            while level + 1 < self.depth && done >= share * total {
                level += 1;
                share += self.alpha[level] / self.alpha_sum;
            }
            level_of[w as usize] = level as u32;
            done += tokens[w as usize] as f64;
        }
        level_of
    }

    /// Give every word of document `d` (not yet seated) a level drawn uniformly.
    fn random_levels(&mut self, d: usize) {
        let counts = &mut self.doc_level_counts[d];
        counts.iter_mut().for_each(|c| *c = 0);
        for l in self.levels[d].iter_mut() {
            *l = self.rng.below(self.depth) as u32;
            counts[*l as usize] += 1;
        }
    }

    /// Take document `d` out of the tree: its words out of its path's nodes, itself
    /// out of their customer counts, and any node left with no documents pruned (the
    /// root always stays). Its levels are kept. Returns the path it had, as a target
    /// in the tree without it.
    fn remove_doc(&mut self, d: usize) -> Target {
        let path = std::mem::take(&mut self.paths[d]);
        for (&w, &l) in self.docs[d].iter().zip(&self.levels[d]) {
            let n = &mut self.nodes[path[l as usize] as usize];
            n.counts[w as usize] -= 1;
            n.total -= 1;
        }
        let mut target = Target { node: path[self.depth - 1], branch: false };
        for (l, &k) in path.iter().enumerate().rev() {
            let n = &mut self.nodes[k as usize];
            n.customers -= 1;
            if n.customers == 0 && l > 0 {
                self.free_node(k);
                target = Target { node: path[l - 1], branch: true };
            }
        }
        target
    }

    /// Seat document `d` (not in the tree) on `target`'s path, creating its new nodes,
    /// and add its words to the path's nodes at their levels: the levels it has
    /// (`Keep`, `Replay`) or new ones drawn one word at a time from
    /// `(n_{d,l} + alpha_l) (n_{k_l,w} + eta) / (n_{k_l} + V eta)` with the counts
    /// including the document's words placed so far (`Sample`). For `Replay` and
    /// `Sample`, returns the sum over words of the log of that expression's
    /// normaliser over levels; 0 for `Keep`.
    fn seat(&mut self, d: usize, target: Target, levels: Levels) -> f64 {
        let depth = self.depth;
        let mut path = vec![NONE; depth];
        let mut x = target.node;
        while x != NONE {
            let n = &self.nodes[x as usize];
            path[n.level as usize] = x;
            x = n.parent;
        }
        if target.branch {
            let mut parent = target.node;
            for (l, slot) in path.iter_mut().enumerate().skip(self.nodes[target.node as usize].level as usize + 1) {
                parent = self.alloc_node(parent, l as u32);
                *slot = parent;
            }
        }
        for &k in &path {
            self.nodes[k as usize].customers += 1;
        }
        let mut score = 0.0;
        if levels == Levels::Keep {
            for (&w, &l) in self.docs[d].iter().zip(&self.levels[d]) {
                let n = &mut self.nodes[path[l as usize] as usize];
                n.counts[w as usize] += 1;
                n.total += 1;
            }
        } else {
            let mut weights = std::mem::take(&mut self.scratch.level_weights);
            let counts = &mut self.doc_level_counts[d];
            counts.iter_mut().for_each(|c| *c = 0);
            for (n, &w) in self.docs[d].iter().enumerate() {
                let w = w as usize;
                let mut total = 0.0;
                for (l, weight) in weights.iter_mut().enumerate() {
                    let node = &self.nodes[path[l] as usize];
                    *weight = (f64::from(counts[l]) + self.alpha[l]) * (f64::from(node.counts[w]) + self.eta)
                        / (f64::from(node.total) + self.eta_v);
                    total += *weight;
                }
                score += total.ln();
                let l = if levels == Levels::Sample {
                    let l = self.rng.categorical(&weights, total);
                    self.levels[d][n] = l as u32;
                    l
                } else {
                    self.levels[d][n] as usize
                };
                let node = &mut self.nodes[path[l] as usize];
                node.counts[w] += 1;
                node.total += 1;
                counts[l] += 1;
            }
            self.scratch.level_weights = weights;
        }
        self.paths[d] = path;
        score
    }

    /// The paper's path step for document `d` (not in the tree): draw its path from
    /// the full conditional given its words' levels (the nCRP prior times the
    /// likelihood of its words at those levels) and seat it there.
    fn gibbs_path(&mut self, d: usize) {
        self.score_paths_conditional(d);
        let sc = &mut self.scratch;
        let (_, total) = softmax(sc.candidates.iter().map(|c| c.1), &mut sc.weights);
        let target = sc.candidates[self.rng.categorical(&sc.weights, total)].0;
        self.seat(d, target, Levels::Keep);
    }

    /// Score every path document `d` (not in the tree) could take by
    /// `ln p(c_d | c_-d, gamma) + ln p(w_d | c, w_-d, z, eta)`: every existing
    /// root-to-leaf path, and every way of branching off the tree with new nodes,
    /// found by depth-first search from the root.
    fn score_paths_conditional(&mut self, d: usize) {
        let depth = self.depth;
        let (eta, eta_v) = (self.eta, self.eta_v);
        let sc = &mut self.scratch;
        for l in 0..depth {
            sc.level_words[l].clear();
            sc.level_totals[l] = 0;
        }
        for (&w, &l) in self.docs[d].iter().zip(&self.levels[d]) {
            sc.level_words[l as usize].push((w, 1));
            sc.level_totals[l as usize] += 1;
        }
        for words in &mut sc.level_words {
            words.sort_unstable();
            words.dedup_by(|b, a| {
                if a.0 == b.0 {
                    a.1 += b.1;
                    true
                } else {
                    false
                }
            });
        }
        sc.new_below[depth] = 0.0;
        for l in (0..depth).rev() {
            sc.new_below[l] =
                sc.new_below[l + 1] + new_word_term(&sc.level_words[l], sc.level_totals[l], eta, eta_v);
        }
        sc.candidates.clear();
        sc.stack.clear();
        let root = &self.nodes[0];
        sc.stack.push((0, word_term(root, &sc.level_words[0], sc.level_totals[0], eta, eta_v)));
        while let Some((k, score)) = sc.stack.pop() {
            let node = &self.nodes[k as usize];
            let l = node.level as usize;
            if l + 1 == depth {
                sc.candidates.push((Target { node: k, branch: false }, score));
                continue;
            }
            let ln_denom = (f64::from(node.customers) + self.gamma).ln();
            sc.candidates
                .push((Target { node: k, branch: true }, score + self.ln_gamma - ln_denom + sc.new_below[l + 1]));
            for &c in &node.children {
                let child = &self.nodes[c as usize];
                let s = score + f64::from(child.customers).ln() - ln_denom
                    + word_term(child, &sc.level_words[l + 1], sc.level_totals[l + 1], eta, eta_v);
                sc.stack.push((c, s));
            }
        }
    }

    /// Score every path document `d` (not in the tree) could take for the joint
    /// move's proposal, with its levels summed out word by word: the log nCRP prior
    /// plus, for each word, the log of `Σ_l (alpha_l / Σ alpha) φ_{c_l}(w)`, where
    /// `φ_k(w) = (n_{k,w} + eta) / (n_k + V eta)` (`1 / V` at a new node). Sets
    /// `scratch.candidates` to those scores and `scratch.priors` to the priors.
    fn score_paths_marginal(&mut self, d: usize) {
        let depth = self.depth;
        let doc = &self.docs[d];
        let len = doc.len();
        let sc = &mut self.scratch;
        sc.candidates.clear();
        sc.priors.clear();
        sc.stack.clear();
        sc.mix.clear();
        sc.mix.resize(depth * len, 0.0);
        let inv_v = 1.0 / self.vocab.len() as f64;
        // Probability mass of the levels below each level, which a branch's new
        // nodes fill with 1/V.
        let mut below = vec![0.0; depth];
        for l in (0..depth - 1).rev() {
            below[l] = below[l + 1] + self.alpha[l + 1] / self.alpha_sum;
        }
        sc.stack.push((0, 0.0));
        while let Some((k, prior)) = sc.stack.pop() {
            let node = &self.nodes[k as usize];
            let l = node.level as usize;
            let theta = self.alpha[l] / self.alpha_sum;
            let denom = f64::from(node.total) + self.eta_v;
            // Children are popped only after their parent, and before any other node
            // at the parent's level, so level l - 1 of `mix` is the parent's.
            for (n, &w) in doc.iter().enumerate() {
                let above = if l == 0 { 0.0 } else { sc.mix[(l - 1) * len + n] };
                sc.mix[l * len + n] = above + theta * (f64::from(node.counts[w as usize]) + self.eta) / denom;
            }
            let row = &sc.mix[l * len..(l + 1) * len];
            if l + 1 == depth {
                let s: f64 = row.iter().map(|m| m.ln()).sum();
                sc.candidates.push((Target { node: k, branch: false }, prior + s));
                sc.priors.push(prior);
                continue;
            }
            let ln_denom = (f64::from(node.customers) + self.gamma).ln();
            let branch_prior = prior + self.ln_gamma - ln_denom;
            let s: f64 = row.iter().map(|m| (m + below[l] * inv_v).ln()).sum();
            sc.candidates.push((Target { node: k, branch: true }, branch_prior + s));
            sc.priors.push(branch_prior);
            for &c in &node.children {
                let child_prior = prior + f64::from(self.nodes[c as usize].customers).ln() - ln_denom;
                sc.stack.push((c, child_prior));
            }
        }
    }

    /// A Metropolis-Hastings move on document `d`'s path and levels together (an
    /// addition to the paper's sampler, which only moves them one at a time): propose
    /// a path from `score_paths_marginal`'s scores and fresh levels drawn along it one
    /// word at a time, and accept by the exact ratio, so the chain's target is
    /// unchanged. It lets a document leave a path whose levels suit it for another
    /// whose levels would, which no single Gibbs step can do.
    fn joint_move(&mut self, d: usize) {
        let old_levels = self.levels[d].clone();
        let old = self.remove_doc(d);
        self.score_paths_marginal(d);
        let sc = &mut self.scratch;
        let (log_z, total) = softmax(sc.candidates.iter().map(|c| c.1), &mut sc.weights);
        let pick = self.rng.categorical(&sc.weights, total);
        let i_old = sc.candidates.iter().position(|c| c.0 == old).expect("the old path is a candidate");
        let (new, q_new, prior_new) = (sc.candidates[pick].0, sc.candidates[pick].1 - log_z, sc.priors[pick]);
        let (q_old, prior_old) = (sc.candidates[i_old].1 - log_z, sc.priors[i_old]);
        // π(c, z) / q(z | c) is prior(c) times the product of the level normalisers
        // (up to a constant), so the ratio needs the old state's normalisers too.
        let score_old = self.seat(d, old, Levels::Replay);
        self.remove_doc(d);
        let score_new = self.seat(d, new, Levels::Sample);
        let log_r = (prior_new + score_new - q_new) - (prior_old + score_old - q_old);
        self.joint_proposed += 1;
        if log_r >= 0.0 || self.rng.next_f64() < log_r.exp() {
            self.joint_accepted += 1;
        } else {
            self.remove_doc(d);
            self.levels[d] = old_levels;
            self.seat(d, old, Levels::Replay);
        }
    }

    /// Word-level swaps (an addition to the paper's sampler). For every internal
    /// node `p`, and every word `w` used at `p`'s level or the next by the documents
    /// in question, propose swapping all those tokens of `w` between the two levels
    /// at once (those at `p` go down to each document's child of `p`, those below
    /// come up to `p`), and accept by the exact posterior ratio. The documents in
    /// question are first all of `p`'s, then those of each child of `p` in turn. A
    /// swap is its own inverse and leaves the set of proposals to visit unchanged, so
    /// each step is a Metropolis update and the scan keeps the posterior. It corrects
    /// a word type that the documents have put at the wrong level together (a root
    /// word at every branch, a branch's word at the root or at each of its leaves),
    /// which moves of one word or one document at a time cannot undo.
    fn word_swaps(&mut self) {
        let mut docs_of: Vec<Vec<u32>> = vec![Vec::new(); self.nodes.len()];
        for (d, path) in self.paths.iter().enumerate() {
            for &k in path {
                docs_of[k as usize].push(d as u32);
            }
        }
        let mut tokens = Vec::new();
        for p in 0..self.nodes.len() {
            let node = &self.nodes[p];
            if !node.alive || node.level as usize + 1 >= self.depth {
                continue;
            }
            let level = node.level;
            let children = node.children.clone();
            self.swap_scan(level, &docs_of[p], &mut tokens);
            for c in children {
                self.swap_scan(level, &docs_of[c as usize], &mut tokens);
            }
        }
    }

    /// The swaps between `level` and `level + 1` for each word, over `docs`.
    fn swap_scan(&mut self, level: u32, docs: &[u32], tokens: &mut Vec<(u32, u32, u32)>) {
        let lg = libm::lgamma;
        let (l, below) = (level as usize, level as usize + 1);
        // (word, document, token index) for the documents' tokens at either level,
        // grouped by word, then document.
        tokens.clear();
        for &d in docs {
            for (i, (&w, &z)) in self.docs[d as usize].iter().zip(&self.levels[d as usize]).enumerate() {
                if z == level || z == level + 1 {
                    tokens.push((w, d, i as u32));
                }
            }
        }
        tokens.sort_unstable();
        // Each node's change in its count of the word, if the swap is accepted.
        let mut change: Vec<(u32, i64)> = Vec::new();
        for group in tokens.chunk_by(|a, b| a.0 == b.0) {
            let w = group[0].0 as usize;
            change.clear();
            let mut delta = 0.0;
            for doc in group.chunk_by(|a, b| a.1 == b.1) {
                let d = doc[0].1 as usize;
                let down = doc.iter().filter(|t| self.levels[d][t.2 as usize] == level).count() as i64;
                let up = doc.len() as i64 - down;
                for (k, by) in [(self.paths[d][l], up - down), (self.paths[d][below], down - up)] {
                    match change.iter_mut().find(|c| c.0 == k) {
                        Some(c) => c.1 += by,
                        None => change.push((k, by)),
                    }
                }
                let (nl, nb) = (f64::from(self.doc_level_counts[d][l]), f64::from(self.doc_level_counts[d][below]));
                let (al, ab) = (self.alpha[l], self.alpha[below]);
                let by = (up - down) as f64;
                delta += lg(nl + by + al) - lg(nl + al) + lg(nb - by + ab) - lg(nb + ab);
            }
            for &(k, by) in &change {
                if by != 0 {
                    let node = &self.nodes[k as usize];
                    let (nw, nt, by) = (f64::from(node.counts[w]), f64::from(node.total), by as f64);
                    delta += lg(nw + by + self.eta) - lg(nw + self.eta) - lg(nt + by + self.eta_v) + lg(nt + self.eta_v);
                }
            }
            if delta >= 0.0 || self.rng.next_f64() < delta.exp() {
                for &(_, d, i) in group {
                    let (d, i) = (d as usize, i as usize);
                    let (from, to) = if self.levels[d][i] == level { (l, below) } else { (below, l) };
                    let (kf, kt) = (self.paths[d][from] as usize, self.paths[d][to] as usize);
                    self.nodes[kf].counts[w] -= 1;
                    self.nodes[kf].total -= 1;
                    self.nodes[kt].counts[w] += 1;
                    self.nodes[kt].total += 1;
                    self.doc_level_counts[d][from] -= 1;
                    self.doc_level_counts[d][to] += 1;
                    self.levels[d][i] = to as u32;
                }
            }
        }
    }

    /// Resample the level of each of document `d`'s words given its path:
    /// `p(level = l) ∝ (n_{d,l} + alpha_l) (n_{k_l,w} + eta) / (n_{k_l} + V eta)`.
    fn sample_levels(&mut self, d: usize) {
        let mut weights = std::mem::take(&mut self.scratch.level_weights);
        let path = &self.paths[d];
        for (n, &w) in self.docs[d].iter().enumerate() {
            let w = w as usize;
            let old = self.levels[d][n] as usize;
            {
                let node = &mut self.nodes[path[old] as usize];
                node.counts[w] -= 1;
                node.total -= 1;
                self.doc_level_counts[d][old] -= 1;
            }
            let mut total = 0.0;
            for (l, weight) in weights.iter_mut().enumerate() {
                let node = &self.nodes[path[l] as usize];
                *weight = (f64::from(self.doc_level_counts[d][l]) + self.alpha[l])
                    * (f64::from(node.counts[w]) + self.eta)
                    / (f64::from(node.total) + self.eta_v);
                total += *weight;
            }
            let new = self.rng.categorical(&weights, total);
            let node = &mut self.nodes[path[new] as usize];
            node.counts[w] += 1;
            node.total += 1;
            self.doc_level_counts[d][new] += 1;
            self.levels[d][n] = new as u32;
        }
        self.scratch.level_weights = weights;
    }

    /// Recompute every count from the assignments (paths and levels) and compare, and
    /// check the tree's links: parents and children agree, every path runs from the
    /// root down one level at a time, and every live node except the root has
    /// documents. Runs after every sweep in debug builds; describes the first
    /// inconsistency found.
    pub fn validate(&self) -> std::result::Result<(), String> {
        let n = self.nodes.len();
        let v = self.vocab.len();
        let mut customers = vec![0u32; n];
        let mut counts = vec![vec![0u32; v]; n];
        for (d, path) in self.paths.iter().enumerate() {
            if path.len() != self.depth {
                return Err(format!("document {d} has a path of length {}", path.len()));
            }
            for (l, &k) in path.iter().enumerate() {
                let node = self.nodes.get(k as usize).ok_or(format!("document {d}: no node {k}"))?;
                if !node.alive || node.level as usize != l {
                    return Err(format!("document {d}: node {k} at level {l} is dead or at level {}", node.level));
                }
                let expected_parent = if l == 0 { NONE } else { path[l - 1] };
                if node.parent != expected_parent {
                    return Err(format!("document {d}: node {k}'s parent is not the path's node above it"));
                }
                customers[k as usize] += 1;
            }
            let mut level_counts = vec![0u32; self.depth];
            if self.levels[d].len() != self.docs[d].len() {
                return Err(format!("document {d} has {} levels for {} words", self.levels[d].len(), self.docs[d].len()));
            }
            for (&w, &l) in self.docs[d].iter().zip(&self.levels[d]) {
                let l = l as usize;
                if l >= self.depth {
                    return Err(format!("document {d}: level {l} beyond depth"));
                }
                level_counts[l] += 1;
                counts[path[l] as usize][w as usize] += 1;
            }
            if level_counts != self.doc_level_counts[d] {
                return Err(format!("document {d}: level counts {:?}, recount {level_counts:?}", self.doc_level_counts[d]));
            }
        }
        if !self.nodes[0].alive || self.nodes[0].parent != NONE || self.nodes[0].level != 0 {
            return Err("node 0 is not a live root".into());
        }
        let mut free = vec![false; n];
        for &k in &self.free {
            free[k as usize] = true;
        }
        for (k, node) in self.nodes.iter().enumerate() {
            if node.alive == free[k] {
                return Err(format!("node {k}: alive {} but on the free list {}", node.alive, free[k]));
            }
            if node.customers != customers[k] {
                return Err(format!("node {k}: {} customers, recount {}", node.customers, customers[k]));
            }
            if node.counts != counts[k] {
                return Err(format!("node {k}: word counts differ from the recount"));
            }
            if node.total != node.counts.iter().sum::<u32>() {
                return Err(format!("node {k}: total {} is not the sum of its counts", node.total));
            }
            if !node.alive {
                if node.customers != 0 || node.total != 0 || !node.children.is_empty() {
                    return Err(format!("node {k}: dead but holds documents, words or children"));
                }
                continue;
            }
            if k != 0 && node.customers == 0 {
                return Err(format!("node {k}: live with no documents"));
            }
            if node.level as usize >= self.depth {
                return Err(format!("node {k}: level {} beyond depth", node.level));
            }
            if (node.level as usize) + 1 == self.depth && !node.children.is_empty() {
                return Err(format!("node {k}: a leaf with children"));
            }
            let mut child_customers = 0;
            for &c in &node.children {
                let child = &self.nodes[c as usize];
                if !child.alive || child.parent != k as u32 || child.level != node.level + 1 {
                    return Err(format!("node {k}: child {c} is dead, has another parent or the wrong level"));
                }
                child_customers += child.customers;
            }
            if (node.level as usize) + 1 < self.depth && child_customers != node.customers {
                return Err(format!("node {k}: {} customers but its children hold {child_customers}", node.customers));
            }
        }
        Ok(())
    }

    /// The fitted model as of now (the sampler can keep sweeping).
    pub fn model(&self) -> Hlda {
        self.clone().into_model()
    }

    /// The fitted model: the tree renumbered in depth-first order from the root
    /// (root 0; children by document count, largest first), each document's path and
    /// levels in those ids, and the log likelihood trace.
    pub fn into_model(self) -> Hlda {
        let key = |k: u32| {
            let n = &self.nodes[k as usize];
            (std::cmp::Reverse(n.customers), std::cmp::Reverse(n.total), k)
        };
        let mut order = Vec::new();
        let mut stack = vec![0u32];
        while let Some(k) = stack.pop() {
            order.push(k);
            let mut children = self.nodes[k as usize].children.clone();
            children.sort_by_key(|&c| key(c));
            stack.extend(children.into_iter().rev());
        }
        let mut new_id = vec![usize::MAX; self.nodes.len()];
        for (i, &k) in order.iter().enumerate() {
            new_id[k as usize] = i;
        }
        let nodes = order
            .iter()
            .enumerate()
            .map(|(id, &k)| {
                let n = &self.nodes[k as usize];
                let mut children: Vec<usize> = n.children.iter().map(|&c| new_id[c as usize]).collect();
                children.sort_unstable();
                let mut words: Vec<(u32, u32)> = n
                    .counts
                    .iter()
                    .enumerate()
                    .filter(|&(_, &c)| c > 0)
                    .map(|(w, &c)| (w as u32, c))
                    .collect();
                words.sort_by_key(|&(w, c)| (std::cmp::Reverse(c), w));
                TopicNode {
                    id,
                    parent: (n.parent != NONE).then(|| new_id[n.parent as usize]),
                    children,
                    level: n.level as usize,
                    num_docs: n.customers as usize,
                    num_words: n.total as usize,
                    word_counts: words,
                }
            })
            .collect();
        let paths = self
            .paths
            .iter()
            .map(|p| p.iter().map(|&k| new_id[k as usize]).collect())
            .collect();
        let levels = self.levels.iter().map(|ls| ls.iter().map(|&l| l as usize).collect()).collect();
        Hlda::from_parts(self.params, self.vocab, self.docs, nodes, paths, levels, self.log_likelihood)
    }
}
