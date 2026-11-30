# hlda

Hierarchical LDA in Rust: topics arranged in a tree, learned from which words occur
together. Each document follows a path from the root of the tree to a leaf, and each of
its words comes from one topic on that path, so words many documents share settle near
the root and specific ones in the leaves. The tree's width is learned from the data.

```rust
use hlda::{Corpus, Hlda, HldaParams};

// Tokenised documents with stop words removed: two themes, and words they all use.
let docs = vec![
    vec!["game", "team", "goal", "season", "coach", "week", "people", "good"],
    vec!["team", "goal", "score", "coach", "fans", "time", "people", "good"],
    vec!["game", "score", "fans", "season", "team", "week", "time", "people"],
    vec!["bread", "flour", "oven", "yeast", "dough", "week", "people", "good"],
    vec!["bread", "dough", "bake", "oven", "crust", "time", "people", "good"],
    vec!["bake", "yeast", "flour", "crust", "bread", "week", "time", "people"],
];
let corpus = Corpus::from_tokens(&docs);
// A root and a level of leaves. A corpus this small needs alpha above tomotopy's
// 0.1, or the sampler may keep every document on one path (see the docs on tuning).
let params = HldaParams {
    depth: 2,
    alpha: 1.0.into(),
    iterations: 200,
    seed: 2,
    ..HldaParams::default()
};
let model = Hlda::fit(&corpus, &params).expect("valid parameters");

// One node a line, `#id (words, documents) : top words`:
// | #0 (21, 6) : people time week good coach
// |   #1 (14, 3) : team fans game goal score
// |   #2 (13, 3) : bread bake crust dough flour
print!("{model}");

// Each document's path runs from the root (node 0) to a leaf.
assert_eq!(model.doc_path(0)[0], 0);
for leaf in model.leaves() {
    let docs: Vec<usize> = model.node_docs(leaf.id).collect();
    let words: Vec<&str> = model.top_words(leaf.id, 3).into_iter().map(|(w, _)| w).collect();
    println!("leaf {}: documents {docs:?}, words {words:?}", leaf.id);
}
```

The [crate docs](https://docs.rs/hlda) explain the model, every parameter, how to read
the tree, and how to tune it. In short, `eta` sets the size of the tree: on 2,867 posts
from 20 Newsgroups, tomotopy's default `eta = 0.01` gave 131 branches and 687 leaves,
`eta = 0.05` gave 18 branches (computing, religion, sports, science, ...), and
`eta = 0.5` collapsed the tree into 3. `gamma` hardly matters, and `alpha` matters on
corpora of a few dozen documents, which need 0.5 or 1 rather than 0.1.

## Compared with the paper and tomotopy

The model is Blei, Griffiths & Jordan, ["The nested Chinese restaurant process and
Bayesian nonparametric inference of topic hierarchies"](https://doi.org/10.1145/1667053.1667056)
(JACM 57(2), 2010; [arXiv:0710.0845](https://arxiv.org/abs/0710.0845)), fitted with the paper's collapsed Gibbs sampler. The parameters,
their names and their defaults (`depth`, `alpha`, `eta`, `gamma`) are those of
[tomotopy](https://bab2min.github.io/tomotopy/)'s `HLDAModel`, and so is the level
prior: a Dirichlet over a fixed number of levels rather than the paper's GEM
distribution, with the hyperparameters held fixed rather than resampled. Where this
crate differs from tomotopy:

- **Starting state.** Word types start at a level set by how many documents use them,
  rather than at random levels, which left the sampler stuck far from planted trees.
  tomotopy's start is `Init::Random`.
- **Seed.** Defaults to 0, so runs reproduce; tomotopy draws one at random.
- **Log likelihood.** The path term is the exact nested-CRP probability of the tree.
- **Optional moves.** `extra_moves` adds two Metropolis-Hastings moves that keep the
  posterior exact (a document's path and levels together, and a word's tokens swapped
  between levels).
- **Not included:** inference on new documents (tomotopy's `infer`), tokenising and
  vocabulary filtering.

The tests check the sampler against the exact posterior on corpora small enough to
enumerate every state, and check that it recovers planted three-level trees.

## Features

- `serde`: save a fitted `Hlda` and load it back (loading checks the parts are
  consistent), and read or write `HldaParams`.

## License

Apache-2.0. Part of [bertopic-rs](https://github.com/CarterCole/bertopic-rs), where the
examples that fit the corpora above live in `crates/hlda/examples/`.
