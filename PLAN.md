# Plan: porting BERTopic to Rust in parallel

All eight units were merged into `main` on 2026-11-29; README.md has the status and
the known gaps.

## Layout since 2026-11-30: three crates

For publishing, the BERTopic crates were folded into one, as Python BERTopic, rust-bert
and fastembed package themselves: one crate with a module per stage and optional
features. Public names are unchanged; only their paths moved.

| was | now, in `crates/bertopic-rs` (package `bertopic-rs`, library `bertopic`) |
|---|---|
| `bertopic-core` | the crate root: `Matrix`, `Csr`, `Topic`, `OUTLIER`, `Prediction`, `Error`, `Result`, the stage traits, `TopicContext`, `TopicWords`; `bertopic::rng` |
| `bertopic` | the crate root: `BERTopic`, `Stages`, `Params` and the rest of the API |
| `bertopic-embed` | `bertopic::backend` (`SentenceTransformer` behind the `candle` feature, `metal` under it) |
| `bertopic-reduce` | `bertopic::dimensionality` (`Umap` behind the default `umap` feature; the vendored rune-umap is the private module `dimensionality::rune_umap`) |
| `bertopic-cluster` | `bertopic::cluster` (`Hdbscan` and its condensed tree behind the default `hdbscan` feature) |
| `bertopic-ctfidf` | `bertopic::vectorizers` |
| `bertopic-represent` | `bertopic::representation` (its `rng` re-export is `bertopic::rng`) |

The fixture readers (`fixtures_dir`, `load_fixture`, `load_matrix_fixture`,
`matrix_from_fixture`) left the public API: they are `src/test_support.rs`, compiled
for the unit tests and included by path in `tests/common/mod.rs` and the benchmark
example. The stage crates' tests are `crates/bertopic-rs/tests/<stage>_parity.rs`; the
vendored UMAP's spectral test is the unit test `dimensionality::spectral_parity`.

`crates/bertopic-eval` becomes `topic-coherence` and `crates/hlda` stays `hlda`; both
are published on their own. The rules and units below describe the original parallel
port, crate by crate.

## The original plan

Eight units, one per crate, built at the same time in separate git worktrees and
merged by the coordinator (the session that started them). `bertopic-core` is
already written; every unit builds against its traits.

### Rules for every unit

- **Stay in your crate.** Edit only `crates/<your crate>/`, `fixtures/<your crate>/`
  and `pyref/<your crate>.py`. Put new dependencies in your crate's own Cargo.toml,
  not the root one. Don't edit `bertopic-core`, the root Cargo.toml, README.md,
  PLAN.md or `fixtures/shared/`.
- **Core changes go through the coordinator.** If a trait or type in
  `bertopic-core` doesn't fit, message the session that started you with the change
  and the reason, and carry on with a local workaround meanwhile.
- **Match the original.** Read the Python source for what you port (it is installed:
  `/Users/carter/Code/ai/bertopic-rs/.venv/lib/python3.12/site-packages/`, for
  example `bertopic/_bertopic.py`, `bertopic/vectorizers/_ctfidf.py`,
  `bertopic/representation/`, `sklearn/feature_extraction/text.py`, `hdbscan/`,
  `umap/`, `gensim/models/coherencemodel.py`). Keep BERTopic's parameter names and
  defaults.
- **Test against Python.** Use `fixtures/shared/` (see below). For more reference
  outputs, write `pyref/<your crate>.py` writing to `fixtures/<your crate>/`, run it
  with `/Users/carter/Code/ai/bertopic-rs/.venv/bin/python` (the venv lives only in
  the main folder, not in worktrees), and commit both. Don't install packages into
  the venv; ask the coordinator.
- **Memory.** The machine hung once from two model runs at the same time. Only
  `bertopic-embed` loads a neural model. Before any run that loads one, check
  `memory_pressure | tail -1` and don't start below 30% free or while another model
  process is using tens of GB (`top -l 1 -o mem -n 5`). Everyone else works from
  the fixtures.
- **Keep it small.** Fixtures over about 1 MB go in as little-endian f32 files with a
  JSON header (`matrix_from_fixture`, now in `crates/bertopic-rs/src/test_support.rs`,
  reads both forms). No outputs or
  scratch files in git.
- **Done** means `cargo test -p <your crate>` passes, including the parity tests,
  `cargo clippy -p <your crate>` is clean, public items have doc comments, and the
  work is committed on your branch. Don't push and don't merge.

### Shared fixtures (`fixtures/shared/`, from `pyref/make_shared.py`)

- `meanings.json`: the corpus (topic names, each item's topic, en/para/zh text).
- `embeddings.json` + `.f32`: all-MiniLM-L6-v2 embeddings of the 240 en and para
  sentences, in `docs` order.
- `vocab_embeddings.json` + `.f32`: the same model's embeddings of the 1068
  vocabulary words.
- `embedded_strings.json` + `.f32` (from `pyref/make_embedded_strings.py`): the
  other strings BERTopic embedded during that fit, with their embeddings: the empty
  string and each topic's 30 words joined with spaces, which MMR embeds.
- `pipeline.json`: Python BERTopic fitted on those 240 documents with those
  embeddings (`umap_model=UMAP(n_neighbors=15, n_components=5, min_dist=0.0,
  metric="cosine", random_state=42)`, `HDBSCAN(min_cluster_size=10)`,
  `CountVectorizer()`, aspects `KeyBERTInspired(random_state=42)` and
  `MaximalMarginalRelevance(diversity=0.3)`): `reduced` (UMAP output),
  `hdbscan_labels`, `hdbscan_probabilities`, `topics` (after BERTopic's
  renumbering by size), `topic_ids`, `vocabulary`, `counts_per_topic`, `c_tf_idf`,
  `topic_words` per aspect, `representative_docs`, `topic_info`, and
  `approximate_distribution`.

### Units

1. **bertopic-ctfidf**: `CountVectorizer` (scikit-learn's, as BERTopic uses it:
   `lowercase`, `token_pattern=r"(?u)\b\w\w+\b"`, `ngram_range`, `stop_words="english"`
   with scikit-learn's list, `min_df`/`max_df` as counts or fractions,
   `max_features`, sorted vocabulary) implementing `Vectorizer`; `ClassTfidf`
   (BERTopic's ClassTfidfTransformer with `bm25_weighting`, `reduce_frequent_words`,
   seed words and multiplier) implementing `Weighting`. Parity: exact vocabulary
   and counts against scikit-learn, `counts_per_topic` and `c_tf_idf` from
   `pipeline.json` to 1e-9 relative, and each option against its own fixture.
2. **bertopic-embed**: a candle sentence-transformers embedder for BERT models
   (all-MiniLM-L6-v2 from the Hugging Face cache, which the Python run already
   filled): tokenise, BERT forward, mean pooling over the attention mask, as
   sentence-transformers does (check whether it normalises for this model). Use
   candle 0.11.1, with a `metal` feature. Also `Precomputed`, an embedder that looks
   texts up in a table. Parity: cosine at least 0.9999 with `embeddings.json` for
   all 240 documents, and with `vocab_embeddings.json` for a sample of words.
3. **bertopic-reduce**: UMAP through an existing crate (survey umap-rs,
   manifolds-rs, fast-umap; pick one and say why in the crate docs) with BERTopic's
   defaults, seeded, including `transform` for new points; `Pca`; and `Identity`
   (BaseDimensionalityReduction). UMAP isn't bit-reproducible across
   implementations, so test structure: on `embeddings.json`, the 15 nearest
   neighbours of each point in the Rust output against those in Python's `reduced`
   (report the overlap and set a floor), trustworthiness of each output against the
   input, and HDBSCAN on the Rust output against Python's topics (ARI). Report the
   numbers in the crate docs.
4. **bertopic-cluster**: HDBSCAN through an existing crate (survey hdbscan and
   petal-clustering; pick one and say why) with BERTopic's defaults, membership
   probabilities, and an approximate predict for new points (as `hdbscan`'s
   `approximate_predict`); `KMeans`; and `Fixed` (given labels, for tests). Parity:
   on `pipeline.json`'s `reduced`, labels against `hdbscan_labels` (ARI, ideally
   identical up to renumbering) and probabilities against `hdbscan_probabilities`;
   approximate predict against `hdbscan.approximate_predict` on held-out points
   (write that fixture).
5. **bertopic-represent**: `KeyBERTInspired` and `MaximalMarginalRelevance` with
   BERTopic's parameters, and a chain that applies several in order, implementing
   `Representation`. Tests embed with a lookup table built from `embeddings.json`
   and `vocab_embeddings.json`, and start from `pipeline.json`'s c-TF-IDF and Main
   words. Parity: the KeyBERT and MMR words in `pipeline.json` (same words in the
   same order, scores to 1e-5).
6. **bertopic-eval**: gensim's CoherenceModel measures `c_npmi`, `c_v`, `u_mass`,
   `c_uci` (same tokenisation, windows and segmentation), topic diversity, NMI and
   ARI. Parity: write `pyref/bertopic-eval.py` computing each with gensim and
   scikit-learn on `pipeline.json`'s topic words over the 240 documents, and match
   to 1e-6.
7. **bertopic** (the pipeline): `BERTopic` with one boxed stage per step and
   BERTopic's API: `fit_transform(docs, embeddings)` (embed if none given, reduce,
   cluster, renumber topics by size with outliers at -1, counts per topic from
   each topic's documents joined, c-TF-IDF, top 10 words, representative documents,
   representation aspects), `transform`, `get_topic`, `get_topic_info` (names like
   `0_word_word_word_word`), `get_document_info`, `approximate_distribution`,
   `find_topics`, `reduce_topics`, `reduce_outliers`, `update_topics`, and the topic
   hierarchy: `hierarchical_topics` (Ward linkage over the cosine distance of the
   topics' c-TF-IDF, with optimal leaf ordering, and c-TF-IDF words for every merged
   node, as `scipy.cluster.hierarchy` and BERTopic compute them) and `get_topic_tree`.
   The other
   crates are being written at the same time, so test with doubles built from the
   fixtures (a reducer returning `reduced`, a clusterer returning
   `hdbscan_labels`, a weighting returning `c_tf_idf`) and check you reproduce
   `topics`, `topic_info` and the Main words. Write an end-to-end test against the
   real crates behind `#[ignore]`, for the coordinator to turn on after merging.
8. **hlda**: hierarchical LDA (Blei, Griffiths & Jordan), the classic multi-level
   topic model, alongside BERTopic for comparison: a nested Chinese restaurant
   process over a tree of fixed depth, each document a path from the root with its
   words spread over that path's levels, fitted by collapsed Gibbs sampling over
   paths and level assignments. Parameters and defaults as tomotopy's `HLDAModel`
   (`depth`, `alpha`, `eta`, `gamma`) and a seed. Output: the tree with each node's
   top words and document count, each document's path, and the model's log
   likelihood. It is lexical like LDA, so on `fixtures/shared/` it shows what a
   word-based hierarchy finds where paraphrases share no words. Parity can't be
   exact (the sampler is random), so test that it recovers a planted hierarchy from
   a synthetic corpus, that the likelihood rises, and that a seed reproduces a run.
