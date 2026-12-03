![BERTOPIC-RS](.github/banner.png)

# bertopic-rs

A Rust port of [BERTopic](https://github.com/MaartenGr/BERTopic): topic modelling that
groups documents by meaning (embeddings, reduced and clustered) and then describes each
group in words with class-based TF-IDF. The result is a bag-of-words topic model
(topics as weighted word lists; documents as topics and topic mixtures) whose topics
come from embedding space instead of word co-occurrence, so paraphrases with no words
in common still land in one topic.

The embedder is a swappable stage: sentence-transformers models, or any precomputed
embeddings, including a language model's hidden states at some layer. That last case
reads out in words the topics a model's own representations form.

## Layout

Three crates, packaged the way Python BERTopic and Rust libraries such as rust-bert and
fastembed are: one crate for the model, with a module per stage and optional features.

| crate | contents |
|---|---|
| `crates/bertopic-rs` (library `bertopic`) | the `BERTopic` pipeline and its API, the stage traits and shared types at the root, and one module per stage (below) |
| `crates/topic-coherence` | gensim's coherence (NPMI, C_v, UMass, UCI), diversity, NMI/ARI, for any topic model; no BERTopic dependency |
| `crates/hlda` | hierarchical LDA (nested CRP, Gibbs sampling), the word-based hierarchy, for comparison; tomotopy's `HLDAModel` defaults |

The modules of `bertopic-rs` follow the Python package's:

| module | stage trait | implementations; default, as in BERTopic, first |
|---|---|---|
| `backend` | `Embedder` | `SentenceTransformer` (all-MiniLM-L6-v2 on candle; feature `candle`, with `metal` under it), `Precomputed` |
| `dimensionality` | `Reducer` | `Umap` (5 components, cosine; feature `umap`, on by default), `Pca`, `Identity` |
| `cluster` | `Clusterer` | `Hdbscan` (min cluster size 10; feature `hdbscan`, on by default), `KMeans`, `Fixed` |
| `vectorizers` | `Vectorizer`, `Weighting` | `CountVectorizer`, `ClassTfidf` (class-based TF-IDF) |
| `representation` | `Representation` | `KeyBertInspired`, `MaximalMarginalRelevance`, `Chain` |

`crates/bertopic-rs/README.md` has a quick start and the feature table. Until November
2026 the stages were separate crates (`bertopic-core`, `bertopic-embed`,
`bertopic-reduce`, `bertopic-cluster`, `bertopic-ctfidf`, `bertopic-represent` and
`bertopic`); the module names above replace them, and the public names inside are the
same.

## Status

Every stage is checked against the Python original on `fixtures/`:

| module or crate | agreement with Python |
|---|---|
| `vectorizers` | vocabulary and counts exact against scikit-learn; c-TF-IDF within 2e-16 |
| `backend` | all-MiniLM-L6-v2 embeddings at cosine 1.0000 (max abs diff 2.5e-7) |
| `dimensionality` | UMAP via a patched, vendored rune-umap: fuzzy graph edge for edge (weights within 4e-7), spectral initialisation within 1.3e-4 rad of scipy's eigenvectors, 15-NN overlap 0.88 with umap-learn's output, trustworthiness 0.91 (umap-learn 0.91), HDBSCAN on it agrees with BERTopic's topics as well as on umap-learn's own (mean ARI 0.56 against 0.58 over 49 seeds, within noise); `transform` matches umap-learn's placement; PCA at f32 precision |
| `cluster` | HDBSCAN on hdbscan's own tree: labels identical, probabilities within 1e-12; end to end ARI 0.997 (tied MST edges); `approximate_predict` the same partition |
| `representation` | KeyBERTInspired and MMR words and order exact given BERTopic's candidates, scores within 1e-5 |
| `topic-coherence` | gensim coherence (`c_npmi`, `c_v`, `u_mass`, `c_uci`), diversity, NMI, ARI within 2.1e-14 |
| `bertopic` (the pipeline) | topics, topic info, words, representative documents, approximate distribution, transform, find_topics, reductions and the topic hierarchy match given the same stage outputs |
| `hlda` | the sampler matches exact posteriors on enumerable corpora; recovers planted trees in 19 of 20 seeds |

End to end (`crates/bertopic-rs/tests/e2e.rs`), the real stages on the 240 shared sentences
find topics at adjusted Rand index 0.44 against Python BERTopic's, in 1.7 s. That is one
UMAP seed (42, a below-average one for the Rust UMAP); averaged over seeds, the UMAP stage
alone gives 0.56, as umap-learn's own output does (see the `dimensionality` row).

### Benchmark: 20 Newsgroups

The Rust and Python pipelines with BERTopic's default stages (UMAP 15 neighbours, 5
components, min_dist 0, cosine; HDBSCAN min cluster size 10; CountVectorizer with English
stop words; c-TF-IDF), from the same all-MiniLM-L6-v2 embeddings, scored by one script:

20 Newsgroups, 18331 documents, 20 labels; mean ± sd over seeds (n per row in brackets)

| run | topics | outliers | NPMI | diversity | NMI | ARI | NMI (assigned) | fit (s) |
|---|---|---|---|---|---|---|---|---|
| python (3) | 216 ± 2 | 37% ± 0% | 0.105 ± 0.004 | 0.82 ± 0.01 | 0.436 ± 0.001 | 0.083 ± 0.001 | 0.578 ± 0.003 | 20.7 ± 1.1 |
| rust on python umap (3) | 217 ± 4 | 37% ± 1% | 0.106 ± 0.002 | 0.82 ± 0.01 | 0.437 ± 0.007 | 0.084 ± 0.007 | 0.577 ± 0.006 | 0.9 ± 0.0 |
| rust (3) | 222 ± 8 | 37% ± 2% | 0.103 ± 0.004 | 0.82 ± 0.00 | 0.434 ± 0.007 | 0.079 ± 0.008 | 0.577 ± 0.005 | 8.4 ± 0.1 |

The Rust topics are as coherent and as close to the newsgroup labels as Python's, within
the spread between seeds, and the fit is about 2.5x faster. Python's UMAP runs
single-threaded when given a seed (`random_state`), as here; ours is seeded and parallel.
ARI is low for both because about 216 topics are scored against 20 labels. The middle
row starts our stages from Python's UMAP output, so it isolates UMAP. Before the UMAP's
SGD sampled edges as umap-learn's does (which closed the 240-sentence gap; see the
`dimensionality` row), the Rust row was already within the seed spread here: NPMI 0.104 ± 0.003, NMI
0.439 ± 0.003, ARI 0.083 ± 0.002, 36% outliers, in 6.7 s. Sampling every edge from both
ends, as umap-learn does, costs the 1.7 s difference.

Reproduce (data from `SetFit/20_newsgroups`; outputs go beside it, outside git):

```bash
.venv/bin/python -I pyref/bench_newsgroups.py prepare /path/to/20newsgroups
.venv/bin/python -I pyref/bench_newsgroups.py fit 0 /path/to/20newsgroups
cargo run --release -p bertopic-rs --example newsgroups -- /path/to/20newsgroups/derived 0 rust
.venv/bin/python -I pyref/bench_score.py /path/to/20newsgroups/derived
```

### Topic trees on 20 Newsgroups

The newsgroups are a hierarchy themselves: 20 groups in 6 families (computers, recreation,
science, politics, religion, for sale). `pyref/bench_tree.py` scores three kinds of tree
against both levels: BERTopic's `hierarchical_topics` (Ward linkage over the topics'
c-TF-IDF), from Python and from Rust, on the benchmark fits; and hLDA (`crates/hlda`,
depth 3, 500 sweeps) on a stratified sample of 2,867 posts (about 150 per group; hLDA
costs far more per document). Dendrogram purity is, over pairs of posts with the same
label, the share of the posts under their lowest common ancestor that carry that label;
chance is the same tree with posts shuffled among its leaves.

| tree | purity, 20 groups (chance) | purity, 6 families (chance) | NMI families, 6-way cut | NMI groups, 20-way cut |
|---|---|---|---|---|
| BERTopic, Python, seed 0 | 0.410 (0.058) | 0.518 (0.208) | 0.385 | 0.557 |
| BERTopic, Rust, seeds 0–2 | 0.398–0.409 (0.057) | 0.520–0.587 (0.21) | 0.383–0.466 | 0.555–0.562 |
| hLDA, tomotopy's eta 0.01 (131 branches, 687 leaves) | 0.111 (0.051) | 0.270 (0.204) | 0.300 | 0.468 |
| hLDA, eta 0.5 (3 branches, 21 leaves) | 0.157 (0.051) | 0.330 (0.204) | 0.102 | 0.368 |

BERTopic rows cover the posts that got a topic (about 63%); scored on hLDA's sample only,
they are the same within 0.03. Findings:
- The Rust tree is as good as Python's, within the spread between seeds. Building it
  takes about 0.35 s against Python's 0.8 s; most of that is counting the words of each
  topic's documents again, as BERTopic does.
- BERTopic's tree is far better than hLDA's: about 7 times chance on the groups against
  2 to 3 times. hLDA with tomotopy's defaults splits the sample into 131 branches; with a
  larger eta it collapses into one branch of generic words. Its default branches are
  topical (sports, drives, religion, for sale, encryption, the Middle East) but small.
- Neither recovers the six families cleanly at the top. BERTopic's lower merges are clean
  (religion 84–98% pure, disk hardware 83%, medicine 71–75%), but its top merges follow
  shared vocabulary: argumentative threads about sports, the Middle East and religion
  share a branch, as do cars, space and for-sale posts. A uuencoded-binary topic
  (`maxaxaxax...`), a known 20 Newsgroups artefact, sits among the latter.

Reproduce, after the benchmark steps (with `tree` on the fits):

```bash
.venv/bin/python -I pyref/bench_newsgroups.py fit 0 /path/to/20newsgroups tree
cargo run --release -p bertopic-rs --example newsgroups -- /path/to/20newsgroups/derived 0 rust tree
.venv/bin/python -I pyref/bench_newsgroups.py hlda-tokens /path/to/20newsgroups
cargo run --release -p hlda --example hlda_newsgroups -- /path/to/20newsgroups/derived 500 0
.venv/bin/python -I pyref/bench_tree.py /path/to/20newsgroups/derived
```

Known gaps:
- **UMAP random streams.** The UMAP layout matches umap-learn's algorithm, but its
  random draws come from its own generator, so a seed gives a different (equally good)
  embedding from umap-learn's with that seed. Over seeds 1 to 50 without 42, HDBSCAN on
  it agrees with BERTopic's topics at a mean ARI of 0.562, against 0.578 on umap-learn's
  output (standard error of the difference 0.021); before the SGD and initialisation were
  ported it was 0.442. On seeds 1 to 5 alone: 0.570 against 0.593, from 0.440.
- **Probabilities.** `calculate_probabilities` and the `"probabilities"` outlier strategy
  need HDBSCAN's per-topic membership vectors, which `Clusterer` doesn't expose yet.
- **Ties.** Where words tie exactly in c-TF-IDF weight at a cut, NumPy's `argpartition`
  picks by its internal order; we break ties by vocabulary index, documented per module.
  One hierarchy merge places its children differently from scipy's `optimal_ordering`:
  our order is cheaper under scipy's own objective (3.788 against 3.883).
- **Not ported:** seed and zero-shot topics, guided and hierarchical topic models,
  merging and deleting topics, `partial_fit`, save and load, and visualisation.

### Consensus topics

A single fit depends on its seeds: on 20 Newsgroups three seeds group the posts they all
assign almost identically (adjusted Rand index 0.97), but only 56-75% of the topics
recur, topic numbers are arbitrary, and a quarter of the posts are outliers in some runs
and not others. `bertopic::consensus` builds topics that keep an identity across runs:
topics of different runs that are each other's best match (Jaccard of their documents at
least 0.5) are linked; groups found in at least 80% of the runs are kept; each gets a
graded membership (each document's share of the runs that put it there) and a core (that
membership cut at 80%); and each is content-addressed by its core, and by its anchors
(the 5 core documents nearest its centroid), with the recipe minus the seeds.

Two independent batches of five seeds each (`examples/consensus.rs`):

| | MiniLM | hub of three language models |
|---|---|---|
| consensus topics per batch | 168 / 172 | 76 / 77 |
| posts in cores | 45-48% | 37% |
| topics matched in the other batch (core Jaccard at least 0.5) | 85%, holding 95% of core posts | 84%, holding 96% |
| ... at least 0.8 | 67% | 53% |
| centroid cosine of matched topics | mean 0.994 (lowest 0.947) | mean 0.998 (lowest 0.989) |
| identical addresses, by whole core | 30 | 13 |
| identical addresses, by anchors | 87 | 40 |

Membership is strongly two-humped: with five runs, 30-35% of posts are in their topic in
every run, 39-50% in none, and 15-26% in between, so the 80% cut decides only borderline
posts. Those borderline posts are what change a whole-core address between batches; the
anchors, always in every run, are steadier. An address therefore names one version of a
topic; versions of the same topic are related by core overlap and centroid cosine
(`consensus::match_consensus`), and membership is best kept graded.

## Testing against the original

`fixtures/` holds outputs of the Python originals, which each crate's tests compare
against. The fixtures and `pyref/` stay in the repository; the published crates ship
only their sources. `pyref/make_shared.py` runs Python BERTopic once on `fixtures/corpus/meanings.txt`
(120 sentences in 12 topics, each with a paraphrase that shares almost no words) and saves
every stage: embeddings, the UMAP output, HDBSCAN labels, counts, c-TF-IDF, topic words
per representation model, and `approximate_distribution`. Recreate the Python
environment with:

```bash
uv venv --python 3.12 .venv && VIRTUAL_ENV=.venv uv pip install -r pyref/requirements.txt
```

`cargo test --workspace` runs every test that needs no model. The embedder's parity
tests and the end-to-end test load all-MiniLM-L6-v2 (from the Hugging Face cache, or
downloaded into it), so they need the `candle` feature:

```bash
cargo test --workspace --features bertopic-rs/candle
```

## License

Apache-2.0. BERTopic is MIT-licensed; see NOTICE.
