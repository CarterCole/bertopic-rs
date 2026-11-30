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
| `bertopic-reduce` | UMAP via a patched, vendored rune-umap: 15-NN overlap 0.84 with umap-learn, trustworthiness 0.90 (umap-learn 0.91); `transform` matches umap-learn's placement; PCA at f32 precision |
| `bertopic-cluster` | HDBSCAN on hdbscan's own tree: labels identical, probabilities within 1e-12; end to end ARI 0.997 (tied MST edges); `approximate_predict` the same partition |
| `bertopic-represent` | KeyBERTInspired and MMR words and order exact given BERTopic's candidates, scores within 1e-5 |
| `bertopic-eval` | gensim coherence (`c_npmi`, `c_v`, `u_mass`, `c_uci`), diversity, NMI, ARI within 2.1e-14 |
| `bertopic` | topics, topic info, words, representative documents, approximate distribution, transform, find_topics, reductions and the topic hierarchy match given the same stage outputs |
| `hlda` | the sampler matches exact posteriors on enumerable corpora; recovers planted trees in 19 of 20 seeds |

End to end (`crates/bertopic/tests/e2e.rs`), the real stages on the 240 shared sentences
find topics at adjusted Rand index 0.48 against Python BERTopic's, in 2.5 s.

### Benchmark: 20 Newsgroups

The Rust and Python pipelines with BERTopic's default stages (UMAP 15 neighbours, 5
components, min_dist 0, cosine; HDBSCAN min cluster size 10; CountVectorizer with English
stop words; c-TF-IDF), from the same all-MiniLM-L6-v2 embeddings, scored by one script:

20 Newsgroups, 18331 documents, 20 labels; mean ± sd over seeds (n per row in brackets)

| run | topics | outliers | NPMI | diversity | NMI | ARI | NMI (assigned) | fit (s) |
|---|---|---|---|---|---|---|---|---|
| python (3) | 216 ± 2 | 37% ± 0% | 0.105 ± 0.004 | 0.82 ± 0.01 | 0.436 ± 0.001 | 0.083 ± 0.001 | 0.578 ± 0.003 | 20.7 ± 1.1 |
| rust on python umap (3) | 217 ± 4 | 37% ± 1% | 0.106 ± 0.002 | 0.82 ± 0.01 | 0.437 ± 0.007 | 0.084 ± 0.007 | 0.577 ± 0.006 | 0.9 ± 0.0 |
| rust (3) | 218 ± 9 | 36% ± 1% | 0.104 ± 0.003 | 0.82 ± 0.01 | 0.439 ± 0.003 | 0.083 ± 0.002 | 0.579 ± 0.003 | 6.7 ± 0.1 |

The Rust topics are as coherent and as close to the newsgroup labels as Python's, within
the spread between seeds, and the fit is about 3x faster. Python's UMAP runs
single-threaded when given a seed (`random_state`), as here; ours is seeded and parallel.
ARI is low for both because about 216 topics are scored against 20 labels. The middle
row starts our stages from Python's UMAP output, so it isolates UMAP: the 240-sentence
gap below doesn't show up in topic quality at this size.

Reproduce (data from `SetFit/20_newsgroups`; outputs go beside it, outside git):

```bash
.venv/bin/python -I pyref/bench_newsgroups.py prepare /path/to/20newsgroups
.venv/bin/python -I pyref/bench_newsgroups.py fit 0 /path/to/20newsgroups
cargo run --release -p bertopic --example newsgroups -- /path/to/20newsgroups/derived 0 rust
.venv/bin/python -I pyref/bench_score.py /path/to/20newsgroups/derived
```

Known gaps:
- **UMAP structure on small inputs.** On the 240 shared sentences, HDBSCAN on our UMAP
  output agrees with BERTopic's topics at a mean ARI of 0.44 over seeds, against 0.59 for
  umap-learn's own output. The likely cause is the spectral initialisation. It does not
  show in the 20 Newsgroups benchmark above.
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
