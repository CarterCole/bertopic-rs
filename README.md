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

| crate | stage | default, as in BERTopic |
|---|---|---|
| `bertopic-core` | shared types (`Matrix`, `Csr`, `Topic`) and the stage traits | |
| `bertopic-embed` | `Embedder` | all-MiniLM-L6-v2 on candle |
| `bertopic-reduce` | `Reducer` | UMAP (5 components, cosine) |
| `bertopic-cluster` | `Clusterer` | HDBSCAN (min cluster size 10) |
| `bertopic-ctfidf` | `Vectorizer`, `Weighting` | CountVectorizer, class-based TF-IDF |
| `bertopic-represent` | `Representation` | KeyBERTInspired, MaximalMarginalRelevance |
| `bertopic-eval` | metrics | coherence (NPMI, C_v, UMass, UCI), diversity, NMI/ARI |
| `bertopic` | the `BERTopic` pipeline and its API | |
| `hlda` | hierarchical LDA (nested CRP, Gibbs sampling), the word-based hierarchy, for comparison | tomotopy's `HLDAModel` defaults |

## Status

Every stage is checked against the Python original on `fixtures/`:

| crate | agreement with Python |
|---|---|
| `bertopic-ctfidf` | vocabulary and counts exact against scikit-learn; c-TF-IDF within 2e-16 |
| `bertopic-embed` | all-MiniLM-L6-v2 embeddings at cosine 1.0000 (max abs diff 2.5e-7) |
| `bertopic-reduce` | UMAP via a patched, vendored rune-umap: fuzzy graph edge for edge (weights within 4e-7), spectral initialisation within 1.3e-4 rad of scipy's eigenvectors, 15-NN overlap 0.88 with umap-learn's output, trustworthiness 0.91 (umap-learn 0.91), HDBSCAN on it agrees with BERTopic's topics as well as on umap-learn's own (mean ARI 0.56 against 0.58 over 49 seeds, within noise); `transform` matches umap-learn's placement; PCA at f32 precision |
| `bertopic-cluster` | HDBSCAN on hdbscan's own tree: labels identical, probabilities within 1e-12; end to end ARI 0.997 (tied MST edges); `approximate_predict` the same partition |
| `bertopic-represent` | KeyBERTInspired and MMR words and order exact given BERTopic's candidates, scores within 1e-5 |
| `bertopic-eval` | gensim coherence (`c_npmi`, `c_v`, `u_mass`, `c_uci`), diversity, NMI, ARI within 2.1e-14 |
| `bertopic` | topics, topic info, words, representative documents, approximate distribution, transform, find_topics, reductions and the topic hierarchy match given the same stage outputs |
| `hlda` | the sampler matches exact posteriors on enumerable corpora; recovers planted trees in 19 of 20 seeds |

End to end (`crates/bertopic/tests/e2e.rs`), the real stages on the 240 shared sentences
find topics at adjusted Rand index 0.44 against Python BERTopic's, in 1.7 s. That is one
UMAP seed (42, a below-average one for the Rust UMAP); averaged over seeds, the UMAP stage
alone gives 0.56, as umap-learn's own output does (see the reduce row).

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
  picks by its internal order; we break ties by vocabulary index, documented per crate.
  One hierarchy merge places its children differently from scipy's `optimal_ordering`:
  our order is cheaper under scipy's own objective (3.788 against 3.883).
- **Not ported:** seed and zero-shot topics, guided and hierarchical topic models,
  merging and deleting topics, `partial_fit`, save and load, and visualisation.

## Testing against the original

`fixtures/` holds outputs of the Python originals, which each crate's tests compare
against. `pyref/make_shared.py` runs Python BERTopic once on `fixtures/corpus/meanings.txt`
(120 sentences in 12 topics, each with a paraphrase that shares almost no words) and saves
every stage: embeddings, the UMAP output, HDBSCAN labels, counts, c-TF-IDF, topic words
per representation model, and `approximate_distribution`. Recreate the Python
environment with:

```bash
uv venv --python 3.12 .venv && VIRTUAL_ENV=.venv uv pip install -r pyref/requirements.txt
```

## License

Apache-2.0. BERTopic is MIT-licensed; see NOTICE.
