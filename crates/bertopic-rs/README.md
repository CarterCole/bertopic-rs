# bertopic-rs

An unofficial Rust port of [BERTopic](https://github.com/MaartenGr/BERTopic) 0.17.4,
Maarten Grootendorst's topic modelling library. It is not affiliated with BERTopic or
its author.

BERTopic embeds documents, reduces the embeddings with UMAP, clusters them with
HDBSCAN, and describes each cluster by class-based TF-IDF over its words. This crate
follows the Python package's algorithms, defaults and API, and checks each stage
against BERTopic's own outputs (see the crate documentation for the numbers and the
known differences).

The package is `bertopic-rs`; the library is `bertopic`:

```toml
[dependencies]
bertopic-rs = "0.1"
```

## Quick start

With embeddings computed elsewhere (here, made up so the example is self-contained),
and BERTopic's default stages: UMAP to 5 dimensions, HDBSCAN with a minimum cluster
size of 10, scikit-learn's `CountVectorizer` and class-based TF-IDF.

```rust
use bertopic::cluster::Hdbscan;
use bertopic::dimensionality::Umap;
use bertopic::vectorizers::{ClassTfidf, CountVectorizer};
use bertopic::{BERTopic, Matrix, Params, RepresentationModel, Stages};

fn main() -> bertopic::Result<()> {
    // 60 short documents on three subjects, and an embedding for each.
    let subjects = [
        ["cat", "kitten", "purr", "whiskers", "litter"],
        ["goal", "striker", "league", "referee", "penalty"],
        ["stock", "bond", "dividend", "investor", "market"],
    ];
    let (mut docs, mut rows) = (Vec::new(), Vec::new());
    for (s, words) in subjects.iter().enumerate() {
        for i in 0..20 {
            docs.push(format!("{} {} and {}", words[i % 5], words[(i + 1) % 5], words[(i + 3) % 5]));
            let mut embedding = vec![0.0f32; 8];
            embedding[s] = 1.0;
            embedding[3 + i % 5] = 0.2;
            rows.push(embedding);
        }
    }
    let docs: Vec<&str> = docs.iter().map(String::as_str).collect();
    let embeddings = Matrix::from_rows(&rows)?;

    let stages = Stages {
        embedder: None,
        reducer: Box::new(Umap::new(42)),
        clusterer: Box::new(Hdbscan::new(10)),
        vectorizer: Box::new(CountVectorizer::default()),
        weighting: Box::new(ClassTfidf::new()),
        reduction_clusterer: None,
        representation: RepresentationModel::default(),
    };
    let mut model = BERTopic::new(stages, Params::default());
    let (topics, _probabilities) = model.fit_transform(&docs, Some(&embeddings))?;
    assert_eq!((topics[0], topics[20], topics[40]), (0, 1, 2));

    let info = model.get_topic_info()?;
    for topic in &info {
        println!("{:>3} {:>3} {}", topic.topic, topic.count, topic.name);
    }
    // 0  20 0_cat_kitten_litter_purr
    // 1  20 1_goal_league_penalty_referee
    // 2  20 2_bond_dividend_investor_market
    assert_eq!(info.len(), 3);
    Ok(())
}
```

To embed the documents in Rust, enable the `candle` feature and give the model a
sentence-transformers embedder, such as BERTopic's default:

```rust,ignore
use bertopic::backend::{SentenceTransformer, cpu_device};

let embedder = SentenceTransformer::from_hub("sentence-transformers/all-MiniLM-L6-v2", &cpu_device())?;
let stages = Stages { embedder: Some(Box::new(embedder)), /* the stages above */ };
let mut model = BERTopic::new(stages, Params::default());
let (topics, _) = model.fit_transform(&docs, None)?;
```

## Layout

As in the Python package, the model and the stage traits are at the root, and each stage
has a module:

| Module | Python | Contents |
|---|---|---|
| `bertopic` | `bertopic.BERTopic` | `BERTopic`, `Stages`, `Params`; the traits `Embedder`, `Reducer`, `Clusterer`, `Vectorizer`, `Weighting`, `Representation`; `Matrix`, `Csr`, `Topic`, `Error` |
| `backend` | `bertopic.backend` | `Precomputed`; `SentenceTransformer` (feature `candle`) |
| `dimensionality` | `bertopic.dimensionality`, `umap` | `Umap` (feature `umap`), `Pca`, `Identity` |
| `cluster` | `bertopic.cluster`, `hdbscan` | `Hdbscan` (feature `hdbscan`), `KMeans`, `Fixed` |
| `vectorizers` | `bertopic.vectorizers`, scikit-learn | `CountVectorizer`, `ClassTfidf` |
| `representation` | `bertopic.representation` | `KeyBertInspired`, `MaximalMarginalRelevance`, `Chain` |

## Features

| Feature | Default | Adds |
|---|---|---|
| `umap` | yes | `dimensionality::Umap`, on a vendored and patched [rune-umap](https://crates.io/crates/rune-umap) (MIT) |
| `hdbscan` | yes | `cluster::Hdbscan`, a port of the `hdbscan` package on [hdbscan-rs](https://crates.io/crates/hdbscan-rs) |
| `candle` | no | `backend::SentenceTransformer`: sentence-transformers BERT models on [candle](https://crates.io/crates/candle-core), from a folder or the Hugging Face Hub |
| `metal` | no | `backend::metal_device`, to run the embedder on an Apple GPU; implies `candle` |

UMAP and HDBSCAN are required dependencies of the Python package, so they are on by
default. With `default-features = false` the crate builds with serde and thiserror
alone, and offers PCA, k-means and the other light stages.

## Not yet ported

`calculate_probabilities`, guided, zero-shot and supervised topics, `topics_over_time`,
`topics_per_class`, `merge_topics`, online `partial_fit`, saving and loading, and the
visualisations. The crate documentation lists the differences from Python in what is
ported.

## Licence

Apache-2.0. The vendored rune-umap in `src/dimensionality/rune_umap` is MIT, with its
licence beside it. BERTopic, which this crate ports, is MIT; see `NOTICE`.
