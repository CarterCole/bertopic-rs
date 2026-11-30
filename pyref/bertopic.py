"""Reference outputs for the methods of the `bertopic` crate that the shared pipeline
fixture does not cover: reduce_topics (fixed and "auto"), reduce_outliers, find_topics,
transform, approximate_distribution with padding, and the representative-document
sampling. Every embedding comes from fixtures/shared/, through a lookup embedder, so no
neural model is loaded.

Run from the repository root:  .venv/bin/python pyref/bertopic.py

Writes fixtures/bertopic/methods.json.
"""

import copy
import itertools
import json
import pathlib
import random

import numpy as np
import pandas as pd
from bertopic import BERTopic
from bertopic.backend import BaseEmbedder
from hdbscan import HDBSCAN, approximate_predict
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize
from umap import UMAP

ROOT = pathlib.Path(__file__).resolve().parent.parent
SHARED = ROOT / "fixtures" / "shared"
OUT = ROOT / "fixtures" / "bertopic"
SEED = 42


def read_matrix(path, key):
    value = json.loads(path.read_text())[key]
    if "f32_file" in value:
        data = np.fromfile(path.parent / value["f32_file"], dtype="<f4")
        return data.reshape(value["rows"], value["cols"]).astype(np.float64)
    return np.asarray(value["data"], dtype=np.float64).reshape(value["rows"], value["cols"])


def dense(m):
    m = np.asarray(m, dtype=np.float64)
    return {"rows": int(m.shape[0]), "cols": int(m.shape[1]), "data": [float(x) for x in m.ravel()]}


def words(pairs):
    return [[w, float(s)] for w, s in pairs]


class Lookup(BaseEmbedder):
    """Returns the fixture embedding of each document or vocabulary word."""

    def __init__(self, table):
        super().__init__()
        self.table = table

    def embed(self, documents, verbose=False):
        return np.asarray([self.table[d] for d in documents], dtype=np.float64)


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    OUT.mkdir(parents=True, exist_ok=True)

    pipe = json.loads((SHARED / "pipeline.json").read_text())
    docs = pipe["docs"]
    emb = read_matrix(SHARED / "embeddings.json", "embeddings")
    vocab_json = json.loads((SHARED / "vocab_embeddings.json").read_text())
    vocab = vocab_json["words"]
    vocab_emb = read_matrix(SHARED / "vocab_embeddings.json", "embeddings")
    assert not set(docs) & set(vocab), "documents and words must not share keys"
    table = {d: emb[i] for i, d in enumerate(docs)}
    table.update({w: vocab_emb[j] for j, w in enumerate(vocab)})

    umap = UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine", random_state=SEED)
    hdb = HDBSCAN(min_cluster_size=10, metric="euclidean", cluster_selection_method="eom", prediction_data=True)
    tm = BERTopic(
        embedding_model=Lookup(table),
        umap_model=umap,
        hdbscan_model=hdb,
        vectorizer_model=CountVectorizer(),
        calculate_probabilities=False,
    )
    topics, probs = tm.fit_transform(docs, embeddings=emb)
    topics = [int(t) for t in topics]
    topic_ids = sorted(set(topics))
    outliers = 1 if -1 in topic_ids else 0

    out = {
        "settings": {"top_n_words": 10, "min_topic_size": 10, "seed": SEED},
        "reduced": dense(tm.umap_model.embedding_),
        "hdbscan_labels": [int(x) for x in tm.hdbscan_model.labels_],
        "hdbscan_probabilities": [float(x) for x in tm.hdbscan_model.probabilities_],
        "topics": topics,
        "topic_ids": topic_ids,
        "topic_embeddings": dense(tm.topic_embeddings_),
        "fit_main": {str(t): words(ws) for t, ws in tm.get_topics().items()},
        "fit_representative_docs": {str(t): d for t, d in tm.get_representative_docs().items()},
    }

    # Representative documents: pandas' seeded sample, as BERTopic draws it.
    documents = pd.DataFrame({"Document": docs, "ID": range(len(docs)), "Topic": topics})
    sampled = (
        documents.drop("Image", axis=1, errors="ignore")
        .groupby("Topic")
        .sample(n=500, replace=True, random_state=42)
        .drop_duplicates()
    )
    out["sample_ids"] = [int(i) for i in sampled["ID"]]

    # The clusterer that reduce_topics("auto") runs on the topic embeddings.
    normalised = normalize(tm.topic_embeddings_, norm="l2")
    auto_labels = HDBSCAN(
        min_cluster_size=2, metric="euclidean", cluster_selection_method="eom", prediction_data=True
    ).fit_predict(normalised[outliers:])
    out["auto_labels"] = [int(x) for x in auto_labels]

    # reduce_topics to a fixed number of topics.
    t4 = copy.deepcopy(tm)
    t4.reduce_topics(docs, nr_topics=4)
    out["reduce_4"] = {
        "topics": [int(t) for t in t4.topics_],
        "main": {str(t): words(ws) for t, ws in t4.get_topics().items()},
        "sizes": {str(k): int(v) for k, v in sorted(t4.topic_sizes_.items())},
        "representative_docs": {str(t): d for t, d in t4.get_representative_docs().items()},
        "topic_embeddings": dense(t4.topic_embeddings_),
    }

    # reduce_topics to "auto".
    ta = copy.deepcopy(tm)
    ta.reduce_topics(docs, nr_topics="auto")
    out["reduce_auto"] = {
        "topics": [int(t) for t in ta.topics_],
        "main": {str(t): words(ws) for t, ws in ta.get_topics().items()},
        "sizes": {str(k): int(v) for k, v in sorted(ta.topic_sizes_.items())},
    }

    # reduce_topics to at least the current count: the topic vectors come from the
    # words' embeddings (BERTopic's keyword representation), and nothing merges.
    t20 = copy.deepcopy(tm)
    t20.reduce_topics(docs, nr_topics=20)
    out["reduce_20"] = {
        "topics": [int(t) for t in t20.topics_],
        "main": {str(t): words(ws) for t, ws in t20.get_topics().items()},
        "topic_embeddings": dense(t20.topic_embeddings_),
    }

    # reduce_outliers, by each strategy that needs no probabilities.
    out["reduce_outliers"] = {
        "topics": topics,
        "distributions": [int(t) for t in tm.reduce_outliers(docs, topics, strategy="distributions")],
        "c-tf-idf": [int(t) for t in tm.reduce_outliers(docs, topics, strategy="c-tf-idf", threshold=0.05)],
        "embeddings": [int(t) for t in tm.reduce_outliers(docs, topics, strategy="embeddings")],
    }

    # find_topics for vocabulary words.
    search = ["bread", "rain", "cash", "concert"]
    out["find_topics"] = {}
    for word in search:
        found, sims = tm.find_topics(word, top_n=5)
        out["find_topics"][word] = {"topics": [int(t) for t in found], "similarity": [float(s) for s in sims]}

    # transform new points: vocabulary words, which are unseen as documents.
    new_docs = vocab[:25]
    new_emb = vocab_emb[:25]
    umap_new = tm.umap_model.transform(new_emb)
    labels, strengths = approximate_predict(tm.hdbscan_model, umap_new)
    preds, pprobs = tm.transform(new_docs, new_emb)
    preds_reduced, _ = t4.transform(new_docs, new_emb)
    out["transform"] = {
        "umap": dense(umap_new),
        "labels": [int(x) for x in labels],
        "strengths": [float(x) for x in strengths],
        "topics": [int(t) for t in preds],
        "probabilities": [float(p) for p in np.asarray(pprobs).ravel()],
        "topics_after_reduce_4": [int(t) for t in preds_reduced],
    }

    # approximate_distribution with padding and a stride of two.
    dist = tm.approximate_distribution(docs, window=3, stride=2, padding=True, min_similarity=0.0)[0]
    out["approximate_distribution_padded"] = dense(dist)

    (OUT / "methods.json").write_text(json.dumps(out))

    # The topic hierarchy (hierarchical_topics, get_topic_tree) on the same fit. The
    # linkage is BERTopic's: Ward on the condensed 1 - cosine distances of the c-TF-IDF
    # rows, with and without optimal_ordering, which the table is built from.
    from scipy.cluster import hierarchy as sch
    from scipy.spatial.distance import squareform
    from sklearn.metrics.pairwise import cosine_similarity

    embeddings = tm.c_tf_idf_[outliers:]
    distance = 1 - cosine_similarity(embeddings)
    np.fill_diagonal(distance, 0)
    condensed = squareform(distance)
    hier = tm.hierarchical_topics(docs)
    records = []
    for _, row in hier.iterrows():
        records.append({
            "Parent_ID": int(row["Parent_ID"]),
            "Parent_Name": row["Parent_Name"],
            "Topics": [int(t) for t in row["Topics"]],
            "Child_Left_ID": int(row["Child_Left_ID"]),
            "Child_Left_Name": row["Child_Left_Name"],
            "Child_Right_ID": int(row["Child_Right_ID"]),
            "Child_Right_Name": row["Child_Right_Name"],
            "Distance": float(row["Distance"]),
        })
    hierarchy = {
        "distance_condensed": [float(x) for x in condensed],
        "linkage_plain": [[float(x) for x in r] for r in sch.linkage(condensed, "ward")],
        "linkage_optimal": [[float(x) for x in r] for r in sch.linkage(condensed, "ward", optimal_ordering=True)],
        "table": records,
        "tree": BERTopic.get_topic_tree(hier),
        "tree_tight": BERTopic.get_topic_tree(hier, tight_layout=True),
        "tree_max_distance": BERTopic.get_topic_tree(hier, max_distance=0.85),
    }
    # The adjacent-leaf objective (the sum of distances between neighbouring leaves, over
    # the condensed matrix that was linked) for scipy's leaf order, and the cheapest order
    # among those the tree allows. Our exact placement reaches the cheapest one.
    square = squareform(condensed)
    n_topics = square.shape[0]
    def leaf_objective(order):
        return float(sum(square[order[i], order[i + 1]] for i in range(len(order) - 1)))
    linkage_plain = sch.linkage(condensed, "ward")
    best = (float("inf"), None)
    for flips in itertools.product([0, 1], repeat=n_topics - 1):
        def leaves(node):
            if node < n_topics:
                return [node]
            i = node - n_topics
            a, b = leaves(int(linkage_plain[i, 0])), leaves(int(linkage_plain[i, 1]))
            return b + a if flips[i] else a + b
        order = leaves(2 * n_topics - 2)
        if leaf_objective(order) < best[0]:
            best = (leaf_objective(order), order)
    scipy_order = [int(x) for x in sch.leaves_list(sch.linkage(condensed, "ward", optimal_ordering=True))]
    hierarchy["leaf_objective"] = {
        "scipy_order": scipy_order,
        "scipy": leaf_objective(scipy_order),
        "cheapest_order": best[1],
        "cheapest": best[0],
    }
    (OUT / "hierarchy.json").write_text(json.dumps(hierarchy))
    print(f"{len(docs)} docs, {len(topic_ids)} topics; reduce_4 -> {len(set(out['reduce_4']['topics']))} topics")
    print("auto topics:", len(set(out["reduce_auto"]["topics"])))


if __name__ == "__main__":
    main()
