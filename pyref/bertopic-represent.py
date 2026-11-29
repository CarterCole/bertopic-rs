"""Reference outputs for crates/bertopic-represent, from BERTopic's own code.

Run from the repository root:  .venv/bin/python -P pyref/bertopic-represent.py
(-P keeps a pyref/bertopic.py in the same folder from shadowing the bertopic package.)

No neural model is loaded. The documents, vocabulary and their embeddings come from
fixtures/shared/, and BERTopic's KeyBERTInspired and MaximalMarginalRelevance run
against a lookup embedder over those tables. Two stand-ins, both recorded in the
fixtures so the Rust tests use the same ones:

- the empty string "" (KeyBERTInspired pads candidate lists with it when a topic has
  fewer than 100 words; its embedding is not in the fixtures) embeds to zeros, so its
  similarity is 0 and it never reaches a topic's top words, as in pipeline.json;
- a space-joined string of words (MaximalMarginalRelevance embeds each topic's words
  joined into one string; that embedding is not in the fixtures) embeds to the mean
  of its words' embeddings.

Writes, under fixtures/bertopic-represent/:
  rng.json              numpy's RandomState(42).choice draws, and the unique documents
                        pandas' groupby(...).sample(replace=True, random_state=42)
                        keeps per topic, for two sample sizes
  representative.json   BERTopic's representative documents per topic, by variant
  keybert.json          KeyBERTInspired candidates and output per topic, for default and
                        other parameters, with and without precomputed embeddings
  mmr.json              MaximalMarginalRelevance output per topic, and mmr() on its own
"""

import json
import pathlib

import numpy as np
import pandas as pd
from bertopic import BERTopic
from bertopic.representation import KeyBERTInspired, MaximalMarginalRelevance
from bertopic.representation._mmr import mmr
from bertopic.vectorizers import ClassTfidfTransformer
from sklearn.feature_extraction.text import CountVectorizer

ROOT = pathlib.Path(__file__).resolve().parent.parent
SHARED = ROOT / "fixtures" / "shared"
OUT = ROOT / "fixtures" / "bertopic-represent"
SEED = 42


def read_matrix(json_name, key):
    meta = json.loads((SHARED / json_name).read_text())
    m = meta[key]
    data = np.fromfile(SHARED / m["f32_file"], dtype="<f4").reshape(m["rows"], m["cols"])
    return meta, data


def load():
    emb_meta, D = read_matrix("embeddings.json", "embeddings")
    voc_meta, W = read_matrix("vocab_embeddings.json", "embeddings")
    pipe = json.loads((SHARED / "pipeline.json").read_text())
    docs = emb_meta["docs"]
    vocab = voc_meta["words"]
    assert pipe["docs"] == docs and pipe["vocabulary"] == vocab
    table = {d: D[i] for i, d in enumerate(docs)}
    table.update({w: W[i] for i, w in enumerate(vocab)})
    return pipe, docs, vocab, D, table


class Lookup:
    """BERTopic-facing embedding model over the fixture tables (see the module docstring)."""

    def __init__(self, table, dim):
        self.table = table
        self.dim = dim

    def _one(self, text):
        if text in self.table:
            return self.table[text]
        if text == "":
            return np.zeros(self.dim, dtype=np.float32)
        words = text.split()
        if len(words) > 1 and all(w in self.table for w in words):
            return np.mean([self.table[w] for w in words], axis=0).astype(np.float32)
        raise KeyError(f"no embedding for {text!r}")

    def embed_documents(self, documents, verbose=False):
        return np.stack([self._one(t) for t in documents])

    def embed_words(self, words, verbose=False):
        return np.stack([self._one(t) for t in words])


def fit_topic_model(pipe, docs, vocab, table, D):
    """A BERTopic with the fitted vectorizer and c-TF-IDF of the pipeline, computed the
    way BERTopic's _c_tf_idf does (fit_transform on the joined topic documents), so the
    c-TF-IDF matrix has BERTopic's in-memory storage order."""
    topics = pipe["topics"]
    topic_ids = pipe["topic_ids"]
    joined = [" ".join(d for d, t in zip(docs, topics) if t == k) for k in topic_ids]
    cv = CountVectorizer()
    X = cv.fit_transform(joined)
    assert list(cv.get_feature_names_out()) == vocab
    ct = ClassTfidfTransformer().fit(X)
    c_tf_idf = ct.transform(X)
    tm = BERTopic()
    tm.embedding_model = Lookup(table, D.shape[1])
    tm.vectorizer_model = cv
    tm.ctfidf_model = ct
    tm.top_n_words = 10
    documents = pd.DataFrame({"Document": docs, "ID": range(len(docs)), "Topic": topics})
    return tm, documents, c_tf_idf, topic_ids


def base_topics(tm, c_tf_idf, vocab, topic_ids, n):
    """BERTopic's _extract_words_per_topic base topics: the top n words per topic,
    best first, as its own code builds them."""
    indices = tm._top_n_idx_sparse(c_tf_idf, n)
    scores = tm._top_n_values_sparse(c_tf_idf, indices)
    sorted_indices = np.argsort(scores, 1)
    indices = np.take_along_axis(indices, sorted_indices, axis=1)
    scores = np.take_along_axis(scores, sorted_indices, axis=1)
    return {
        label: [
            (vocab[word_index], float(score)) if word_index is not None and score > 0 else ("", 0.00001)
            for word_index, score in zip(indices[index][::-1], scores[index][::-1])
        ]
        for index, label in enumerate(topic_ids)
    }


def unique_sampled(documents, nr_samples):
    """Per topic, the unique documents pandas' sample keeps (drop_duplicates after
    groupby.sample), in order of first appearance."""
    sampled = documents.groupby("Topic").sample(n=nr_samples, replace=True, random_state=SEED).drop_duplicates()
    out = {}
    for k in sorted(documents.Topic.unique()):
        out[int(k)] = [int(i) for i in sampled.index[sampled.Topic == k].tolist()]
    return out


def rng_fixture():
    cases = []
    for n, size in [(1, 5), (2, 7), (7, 20), (50, 60), (240, 40), (433, 30)]:
        draws = np.random.RandomState(SEED).choice(n, size=size, replace=True).tolist()
        cases.append({"n": n, "size": size, "draws": [int(x) for x in draws]})
    return cases


def keybert_variant(tm, documents, c_tf_idf, topic_ids, kb, embeddings=None):
    labels = {k: None for k in topic_ids}
    _, repr_docs, repr_idx, repr_doc_ids = tm._extract_representative_docs(
        c_tf_idf, documents, labels, kb.nr_samples, kb.nr_repr_docs
    )
    candidates = kb._extract_candidate_words(tm, c_tf_idf, labels)
    out = kb.extract_topics(tm, documents, c_tf_idf, labels, embeddings)
    return {
        "params": {
            "top_n_words": kb.top_n_words,
            "nr_repr_docs": kb.nr_repr_docs,
            "nr_samples": kb.nr_samples,
            "nr_candidate_words": kb.nr_candidate_words,
            "random_state": kb.random_state,
        },
        "precomputed_embeddings": embeddings is not None,
        "representative_doc_ids": {str(k): [int(i) for i in ids] for k, ids in zip(topic_ids, repr_doc_ids)},
        "candidates": {str(k): list(candidates[k]) for k in topic_ids},
        "words": {str(k): [[w, float(s)] for w, s in out[k]] for k in topic_ids},
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pipe, docs, vocab, D, table = load()
    tm, documents, c_tf_idf, topic_ids = fit_topic_model(pipe, docs, vocab, table, D)

    rng = {"seed": SEED, "choice": rng_fixture(), "sampling": []}
    for nr_samples in [500, 50]:
        rng["sampling"].append({"nr_samples": nr_samples, "unique": {str(k): v for k, v in unique_sampled(documents, nr_samples).items()}})
    (OUT / "rng.json").write_text(json.dumps(rng, indent=1))

    keybert = {"topic_ids": topic_ids, "variants": {}}
    variants = {
        "default": KeyBERTInspired(random_state=SEED),
        "small": KeyBERTInspired(top_n_words=5, nr_repr_docs=3, nr_samples=50, nr_candidate_words=40, random_state=7),
    }
    representative = {"variants": {}}
    for name, kb in variants.items():
        keybert["variants"][name] = keybert_variant(tm, documents, c_tf_idf, topic_ids, kb)
        representative["variants"][name] = {
            "nr_samples": kb.nr_samples,
            "nr_repr_docs": kb.nr_repr_docs,
            "representative_doc_ids": keybert["variants"][name]["representative_doc_ids"],
        }
    # Precomputed embeddings: BERTopic 0.17.4 indexes the document embeddings by each
    # representative document's position in the flat list (see keybert.rs).
    keybert["variants"]["default_precomputed"] = keybert_variant(
        tm, documents, c_tf_idf, topic_ids, KeyBERTInspired(random_state=SEED), embeddings=D
    )
    (OUT / "keybert.json").write_text(json.dumps(keybert, indent=1))
    (OUT / "representative.json").write_text(json.dumps(representative, indent=1))

    base = base_topics(tm, c_tf_idf, vocab, topic_ids, 30)
    mmr_out = {"base_words": {str(k): [[w, s] for w, s in base[k]] for k in topic_ids}, "diversity": {}, "pure": []}
    for diversity in [0.3, 0.1]:
        rep = MaximalMarginalRelevance(diversity=diversity)
        out = rep.extract_topics(tm, documents, c_tf_idf, base)
        mmr_out["diversity"][str(diversity)] = {str(k): [[w, float(s)] for w, s in out[k]] for k in topic_ids}
    # mmr() on its own, with the stand-in topic embedding for each topic's 30 words.
    embedder = Lookup(table, D.shape[1])
    for diversity in [0.0, 0.1, 0.3, 0.7, 1.0]:
        per_topic = {}
        for k in topic_ids:
            words = [w for w, _ in base[k]]
            word_emb = embedder.embed_words(words)
            doc_emb = embedder.embed_words([" ".join(words)]).reshape(1, -1)
            selected = mmr(doc_emb, word_emb, words, diversity, 10)
            per_topic[str(k)] = selected
        mmr_out["pure"].append({"diversity": diversity, "top_n": 10, "selected": per_topic})
    (OUT / "mmr.json").write_text(json.dumps(mmr_out, indent=1))
    print("wrote", sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
