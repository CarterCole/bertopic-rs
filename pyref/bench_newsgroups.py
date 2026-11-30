"""20 Newsgroups benchmark, the Python side: prepare the documents and embeddings, and
fit Python BERTopic with its default stages for a few seeds.

    .venv/bin/python pyref/bench_newsgroups.py prepare [CORPUS]
    .venv/bin/python pyref/bench_newsgroups.py fit SEED [CORPUS] [tree]
    .venv/bin/python pyref/bench_newsgroups.py hlda-tokens [CORPUS]

CORPUS is the folder holding train.parquet and test.parquet from SetFit/20_newsgroups
(default /Users/carter/Code/ai/corpora/20newsgroups). Everything is written under
CORPUS/derived/, outside git:
  docs.json        the non-empty documents, their labels and the label names
  minilm.json/.f32 all-MiniLM-L6-v2 embeddings of the documents (rows in docs order)
  runs/python_seedN.json              topics, top 10 words per topic, fit time
  runs/python_reduced_seedN.json/.f32 the UMAP output of that fit, for the Rust
                                      pipeline's diagnostic run on Python's UMAP

The fit matches BERTopic's defaults (UMAP n_neighbors 15, n_components 5, min_dist 0,
cosine; HDBSCAN min_cluster_size 10, eom) with CountVectorizer(stop_words="english"),
no embedding model (embeddings are given), so BERTopic's English preprocessing applies,
and calculate_probabilities off.
"""

import json
import pathlib
import sys
import time

import numpy as np
import pyarrow.parquet as pq

DEFAULT_CORPUS = pathlib.Path("/Users/carter/Code/ai/corpora/20newsgroups")
MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def write_f32(path_json, header, matrix):
    m = np.ascontiguousarray(matrix, dtype="<f4")
    f32 = path_json.with_suffix(".f32")
    f32.write_bytes(m.tobytes())
    header = dict(header)
    header["embeddings"] = {"rows": int(m.shape[0]), "cols": int(m.shape[1]), "f32_file": f32.name}
    path_json.write_text(json.dumps(header))


def read_f32(path_json):
    h = json.loads(path_json.read_text())
    e = h["embeddings"]
    data = np.frombuffer((path_json.parent / e["f32_file"]).read_bytes(), dtype="<f4")
    return data.reshape(e["rows"], e["cols"])


def prepare(corpus):
    out = corpus / "derived"
    out.mkdir(parents=True, exist_ok=True)
    docs, labels, names = [], [], {}
    for split in ["train", "test"]:
        t = pq.read_table(corpus / f"{split}.parquet").to_pydict()
        for text, label, name in zip(t["text"], t["label"], t["label_text"]):
            names[int(label)] = name
            if text and text.strip():
                docs.append(text)
                labels.append(int(label))
    label_names = [names[i] for i in sorted(names)]
    (out / "docs.json").write_text(json.dumps({"docs": docs, "labels": labels, "label_names": label_names}))
    print(f"{len(docs)} non-empty documents in {len(label_names)} groups")

    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(MODEL)
    t0 = time.perf_counter()
    emb = model.encode(docs, batch_size=64, convert_to_numpy=True, show_progress_bar=False)
    print(f"embedded in {time.perf_counter() - t0:.1f}s: {emb.shape}")
    write_f32(out / "minilm.json", {"model": MODEL}, emb)


def fit(corpus, seed, tree=False):
    from bertopic import BERTopic
    from hdbscan import HDBSCAN
    from sklearn.feature_extraction.text import CountVectorizer
    from umap import UMAP

    out = corpus / "derived"
    runs = out / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    docs = json.loads((out / "docs.json").read_text())["docs"]
    emb = read_f32(out / "minilm.json")
    tm = BERTopic(
        embedding_model=None,
        umap_model=UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine", random_state=seed),
        hdbscan_model=HDBSCAN(min_cluster_size=10, metric="euclidean", cluster_selection_method="eom", prediction_data=True),
        vectorizer_model=CountVectorizer(stop_words="english"),
        calculate_probabilities=False,
    )
    t0 = time.perf_counter()
    topics, _ = tm.fit_transform(docs, embeddings=emb)
    seconds = time.perf_counter() - t0
    ids = sorted(set(int(t) for t in topics))
    words = {str(t): [w for w, _ in tm.get_topic(t)][:10] for t in ids}
    record = {"impl": "python", "seed": seed, "fit_seconds": seconds, "topics": [int(t) for t in topics], "topic_words": words}
    if tree:
        t0 = time.perf_counter()
        hier = tm.hierarchical_topics(docs)
        record["hierarchy_seconds"] = time.perf_counter() - t0
        record["hierarchy"] = [
            {
                "parent_id": int(r.Parent_ID),
                "parent_name": str(r.Parent_Name),
                "topics": [int(t) for t in r.Topics],
                "child_left_id": int(r.Child_Left_ID),
                "child_right_id": int(r.Child_Right_ID),
                "distance": float(r.Distance),
            }
            for r in hier.itertuples()
        ]
        record["topic_tree"] = tm.get_topic_tree(hier)
        print(f"hierarchy: {len(hier)} merges in {record['hierarchy_seconds']:.1f}s")
    (runs / f"python_seed{seed}.json").write_text(json.dumps(record))
    write_f32(runs / f"python_reduced_seed{seed}.json", {"seed": seed}, tm.umap_model.embedding_)
    n = len([t for t in ids if t != -1])
    print(f"seed {seed}: {n} topics, {sum(t == -1 for t in topics)} outliers, {seconds:.1f}s")


def hlda_tokens(corpus, per_group=150, max_tokens=200, seed=0):
    """A stratified sample for hLDA, which costs far more per document than BERTopic:
    `per_group` documents from each newsgroup, tokenised as BERTopic counts them
    (English preprocessing, then CountVectorizer with English stop words), keeping words
    in at least 5 and at most half of the sampled documents, and the first `max_tokens`
    tokens of each."""
    import random
    import re

    from sklearn.feature_extraction.text import CountVectorizer

    out = corpus / "derived"
    d = json.loads((out / "docs.json").read_text())
    rng = random.Random(seed)
    by_label = {}
    for i, label in enumerate(d["labels"]):
        by_label.setdefault(label, []).append(i)
    picked = sorted(i for rows in by_label.values() for i in rng.sample(rows, min(per_group, len(rows))))

    def clean(doc):
        doc = doc.replace("\n", " ").replace("\t", " ")
        return re.sub(r"[^A-Za-z0-9 ]+", "", doc)

    texts = [clean(d["docs"][i]) for i in picked]
    cv = CountVectorizer(stop_words="english", min_df=5, max_df=0.5).fit(texts)
    vocab = set(cv.get_feature_names_out())
    analyzer = cv.build_analyzer()
    tokens = [[w for w in analyzer(t) if w in vocab][:max_tokens] for t in texts]
    keep = [k for k, t in enumerate(tokens) if len(t) >= 5]
    record = {
        "doc_index": [picked[k] for k in keep],
        "labels": [d["labels"][picked[k]] for k in keep],
        "tokens": [tokens[k] for k in keep],
        "settings": {"per_group": per_group, "max_tokens": max_tokens, "min_df": 5, "max_df": 0.5, "seed": seed},
    }
    (out / "hlda_tokens.json").write_text(json.dumps(record))
    n_tok = sum(len(t) for t in record["tokens"])
    print(f"hLDA sample: {len(keep)} documents, {n_tok} tokens, {len(vocab)} words")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "prepare":
        prepare(pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_CORPUS)
    elif cmd == "fit":
        fit(
            pathlib.Path(sys.argv[3]) if len(sys.argv) > 3 else DEFAULT_CORPUS,
            int(sys.argv[2]),
            tree=len(sys.argv) > 4 and sys.argv[4] == "tree",
        )
    elif cmd == "hlda-tokens":
        hlda_tokens(pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_CORPUS)
    else:
        raise SystemExit(f"unknown command {cmd!r}")
