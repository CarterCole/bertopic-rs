"""Run Python BERTopic once on the meanings corpus and save every stage's output, so
each Rust crate can be checked against the original without running a model.

Run from the repository root:  .venv/bin/python pyref/make_shared.py

Writes, under fixtures/shared/:
  meanings.json   the corpus: topic names, each item's topic, and its en/para/zh text
  embeddings.json all-MiniLM-L6-v2 embeddings of the en and para sentences (240 x 384)
  vocab_embeddings.json  the same model's embeddings of every vocabulary word, which
                  KeyBERTInspired and MaximalMarginalRelevance embed
  pipeline.json   BERTopic fitted on those 240 documents and embeddings: the UMAP
                  output, HDBSCAN labels and probabilities, the vocabulary, counts per
                  topic, c-TF-IDF, topic words for each representation aspect, the
                  topic info table, and approximate_distribution
Matrices are {"rows", "cols", "data": row-major}, or for the large embedding
matrices {"rows", "cols", "f32_file": name} with the values as little-endian f32 in
that file beside the JSON; sparse ones are CSR {"rows", "cols", "indptr", "indices",
"values"}.
"""

import json
import pathlib
import random

import numpy as np
from bertopic import BERTopic
from bertopic.representation import KeyBERTInspired, MaximalMarginalRelevance
from hdbscan import HDBSCAN
from scipy.sparse import csr_matrix
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import CountVectorizer
from umap import UMAP

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "fixtures" / "shared"
SEED = 42
MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def dense(m):
    m = np.asarray(m, dtype=np.float64)
    return {"rows": int(m.shape[0]), "cols": int(m.shape[1]), "data": [float(x) for x in m.ravel()]}


def dense_f32(name, m):
    m = np.ascontiguousarray(m, dtype="<f4")
    (OUT / name).write_bytes(m.tobytes())
    return {"rows": int(m.shape[0]), "cols": int(m.shape[1]), "f32_file": name}


def sparse(m):
    m = csr_matrix(m)
    m.sort_indices()
    return {
        "rows": int(m.shape[0]),
        "cols": int(m.shape[1]),
        "indptr": [int(x) for x in m.indptr],
        "indices": [int(x) for x in m.indices],
        "values": [float(x) for x in m.data],
    }


def read_meanings(path):
    topics, topic, en, para, zh = [], [], [], [], []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line.startswith("## "):
            topics.append(line[3:].strip())
        elif line and not line.startswith("#"):
            a, b, c = (p.strip() for p in line.split("|"))
            topic.append(len(topics) - 1)
            en.append(a)
            para.append(b)
            zh.append(c)
    return {"topics": topics, "topic": topic, "en": en, "para": para, "zh": zh}


def words(d):
    return {str(t): [[w, float(s)] for w, s in ws] for t, ws in d.items()}


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    corpus = read_meanings(ROOT / "fixtures" / "corpus" / "meanings.txt")
    (OUT / "meanings.json").write_text(json.dumps(corpus, ensure_ascii=False, indent=1))

    docs = corpus["en"] + corpus["para"]
    model = SentenceTransformer(MODEL)
    emb = model.encode(docs, normalize_embeddings=False, convert_to_numpy=True)
    (OUT / "embeddings.json").write_text(json.dumps({"model": MODEL, "docs": docs, "embeddings": dense_f32("embeddings.f32", emb)}))

    umap = UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine", random_state=SEED)
    hdb = HDBSCAN(min_cluster_size=10, metric="euclidean", cluster_selection_method="eom", prediction_data=True)
    vec = CountVectorizer()
    aspects = {
        "KeyBERT": KeyBERTInspired(random_state=SEED),
        "MMR": MaximalMarginalRelevance(diversity=0.3),
    }
    tm = BERTopic(
        embedding_model=model,
        umap_model=umap,
        hdbscan_model=hdb,
        vectorizer_model=vec,
        representation_model=aspects,
        calculate_probabilities=False,
    )
    topics, probs = tm.fit_transform(docs, embeddings=emb)

    info = tm.get_topic_info()
    topic_ids = sorted(set(topics))
    # Counts per topic, as BERTopic builds them: each topic's documents joined by spaces.
    joined = [" ".join(d for d, t in zip(docs, topics) if t == k) for k in topic_ids]
    counts = vec.transform(joined)
    dist, _ = tm.approximate_distribution(docs, calculate_tokens=False)
    pipeline = {
        "settings": {
            "umap": {"n_neighbors": 15, "n_components": 5, "min_dist": 0.0, "metric": "cosine", "random_state": SEED},
            "hdbscan": {"min_cluster_size": 10, "metric": "euclidean", "cluster_selection_method": "eom"},
            "vectorizer": "CountVectorizer()",
            "representation": {"KeyBERT": "KeyBERTInspired(random_state=42)", "MMR": "MaximalMarginalRelevance(diversity=0.3)"},
        },
        "docs": docs,
        "reduced": dense(tm.umap_model.embedding_),
        "hdbscan_labels": [int(x) for x in tm.hdbscan_model.labels_],
        "hdbscan_probabilities": [float(x) for x in tm.hdbscan_model.probabilities_],
        "topics": [int(t) for t in topics],
        "probabilities": [float(p) for p in np.asarray(probs).ravel()],
        "topic_ids": [int(t) for t in topic_ids],
        "vocabulary": [str(w) for w in vec.get_feature_names_out()],
        "counts_per_topic": sparse(counts),
        "c_tf_idf": sparse(tm.c_tf_idf_),
        "topic_words": {
            "Main": words({t: tm.get_topic(t) for t in topic_ids}),
            **{a: words({t: tm.topic_aspects_[a][t] for t in topic_ids}) for a in aspects},
        },
        "representative_docs": {str(t): d for t, d in tm.get_representative_docs().items()},
        "topic_info": {
            "Topic": [int(x) for x in info["Topic"]],
            "Count": [int(x) for x in info["Count"]],
            "Name": [str(x) for x in info["Name"]],
        },
        "approximate_distribution": dense(dist),
    }
    (OUT / "pipeline.json").write_text(json.dumps(pipeline, ensure_ascii=False))
    vocab = [str(w) for w in vec.get_feature_names_out()]
    vocab_emb = model.encode(vocab, normalize_embeddings=False, convert_to_numpy=True)
    (OUT / "vocab_embeddings.json").write_text(json.dumps({"model": MODEL, "words": vocab, "embeddings": dense_f32("vocab_embeddings.f32", vocab_emb)}))
    print(f"{len(docs)} docs, {len(topic_ids)} topics ({sum(t == -1 for t in topics)} outliers)")
    print(info[["Topic", "Count", "Name"]].to_string())


if __name__ == "__main__":
    main()
