"""Record every string BERTopic embeds while fitting the shared pipeline, beyond the
documents and vocabulary words already in fixtures/shared/. MaximalMarginalRelevance,
for example, embeds each topic's words joined with spaces.

Run from the repository root after make_shared.py:
    .venv/bin/python pyref/make_embedded_strings.py

It refits exactly as make_shared.py does, checks the fit reproduces
fixtures/shared/pipeline.json (topics and c-TF-IDF), and writes
fixtures/shared/embedded_strings.json + .f32: each extra string, in first-seen
order, with the embedding the model returned for it during the fit.
"""

import json
import pathlib
import random

import numpy as np
from bertopic import BERTopic
from bertopic.backend._sentencetransformers import SentenceTransformerBackend
from bertopic.representation import KeyBERTInspired, MaximalMarginalRelevance
from hdbscan import HDBSCAN
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import CountVectorizer
from umap import UMAP

ROOT = pathlib.Path(__file__).resolve().parent.parent
SHARED = ROOT / "fixtures" / "shared"
SEED = 42
MODEL = "sentence-transformers/all-MiniLM-L6-v2"


SEEN: dict = {}


def record(embed):
    """Wrap BERTopic's backend `embed` to remember every string and its embedding
    (BERTopic wraps its own copy of the model, so the backend is the place to look)."""

    def wrapped(self, documents, verbose=False):
        out = embed(self, documents, verbose)
        texts = [documents] if isinstance(documents, str) else list(documents)
        for t, row in zip(texts, np.asarray(out).reshape(len(texts), -1)):
            SEEN.setdefault(t, np.array(row, dtype=np.float32))
        return out

    return wrapped


SentenceTransformerBackend.embed = record(SentenceTransformerBackend.embed)


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    pipeline = json.loads((SHARED / "pipeline.json").read_text())
    vocab = set(json.loads((SHARED / "vocab_embeddings.json").read_text())["words"])
    docs = pipeline["docs"]
    model = SentenceTransformer(MODEL)
    emb = model.encode(docs, normalize_embeddings=False, convert_to_numpy=True)

    tm = BERTopic(
        embedding_model=model,
        umap_model=UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine", random_state=SEED),
        hdbscan_model=HDBSCAN(min_cluster_size=10, metric="euclidean", cluster_selection_method="eom", prediction_data=True),
        vectorizer_model=CountVectorizer(),
        representation_model={
            "KeyBERT": KeyBERTInspired(random_state=SEED),
            "MMR": MaximalMarginalRelevance(diversity=0.3),
        },
        calculate_probabilities=False,
    )
    topics, _ = tm.fit_transform(docs, embeddings=emb)

    assert [int(t) for t in topics] == pipeline["topics"], "topics differ from pipeline.json"
    c = tm.c_tf_idf_.tocsr()
    c.sort_indices()
    ref = pipeline["c_tf_idf"]
    assert list(c.indptr) == ref["indptr"] and list(c.indices) == ref["indices"], "c-TF-IDF pattern differs"
    assert np.allclose(c.data, ref["values"], rtol=1e-12, atol=0), "c-TF-IDF values differ"

    seen = SEEN
    print(f"{len(seen)} strings embedded during the fit")
    extra = [(t, v) for t, v in seen.items() if t not in vocab and t not in set(docs)]
    if not extra:
        raise SystemExit("no strings beyond the documents and vocabulary were embedded")
    rows = np.stack([v for _, v in extra]).astype("<f4")
    (SHARED / "embedded_strings.f32").write_bytes(rows.tobytes())
    (SHARED / "embedded_strings.json").write_text(
        json.dumps(
            {
                "model": MODEL,
                "strings": [t for t, _ in extra],
                "embeddings": {"rows": int(rows.shape[0]), "cols": int(rows.shape[1]), "f32_file": "embedded_strings.f32"},
            },
            ensure_ascii=False,
        )
    )
    print(f"fit reproduces pipeline.json; {len(extra)} strings beyond the documents and vocabulary")
    for t, _ in extra[:10]:
        print(" ", repr(t[:90]))


if __name__ == "__main__":
    main()
