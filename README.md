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
