"""Reference outputs for bertopic-reduce, from umap-learn and scikit-learn.

Run from the repository root:  .venv/bin/python pyref/bertopic-reduce.py

Loads only fixtures/shared/ (no neural model). Writes, under fixtures/bertopic-reduce/:
  umap_transform.json   umap-learn fitted on the 240 documents with BERTopic's UMAP
                        settings, then transform() of 100 held-out vocabulary
                        embeddings (indices into shared/vocab_embeddings.json)
  pca.json              scikit-learn PCA(5) fitted on the 240 documents: components,
                        mean, explained variance, and the transforms of the documents
                        and of the held-out words
  trustworthiness.json  sklearn.manifold.trustworthiness (cosine, k = 15) of the
                        umap-learn, refit and PCA embeddings, to check the Rust score

HDBSCAN check on a Rust output (not committed; the output is written by the ignored
test `write_umap_output_for_hdbscan_check` in crates/bertopic-rs/tests/reduce_parity.rs):

  .venv/bin/python pyref/bertopic-reduce.py --hdbscan-check PATH_TO_RUST_OUTPUT.json

prints the ARI of hdbscan.HDBSCAN(min_cluster_size=10) on that embedding against
BERTopic's topics, umap-learn's own ARI, and umap-learn's ARI over five other seeds
(the spread from seed noise alone).
"""

import json
import pathlib
import sys
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import trustworthiness
from umap import UMAP

ROOT = pathlib.Path(__file__).resolve().parent.parent
SHARED = ROOT / "fixtures" / "shared"
OUT = ROOT / "fixtures" / "bertopic-reduce"
SEED = 42
K = 15
N_HELD_OUT = 100


def load_dense(obj, base):
    if "f32_file" in obj:
        raw = np.fromfile(base / obj["f32_file"], dtype="<f4")
        return raw.reshape(obj["rows"], obj["cols"])
    return np.asarray(obj["data"], dtype=np.float64).reshape(obj["rows"], obj["cols"])


def dense(m):
    m = np.asarray(m, dtype=np.float64)
    return {"rows": int(m.shape[0]), "cols": int(m.shape[1]), "data": [float(x) for x in m.ravel()]}


def hdbscan_labels(points):
    from hdbscan import HDBSCAN

    return HDBSCAN(min_cluster_size=10, metric="euclidean", cluster_selection_method="eom").fit_predict(points)


def adjusted_rand(a, b):
    from sklearn.metrics import adjusted_rand_score

    return float(adjusted_rand_score(a, b))


def hdbscan_check(path):
    """ARI of HDBSCAN on a Rust output against BERTopic's topics, beside umap-learn's
    own ARI and the spread over umap-learn seeds (the baseline for seed noise)."""
    pipeline = json.loads((SHARED / "pipeline.json").read_text())
    topics = np.asarray(pipeline["topics"])
    reduced = np.asarray(pipeline["reduced"]["data"], dtype=np.float64).reshape(
        pipeline["reduced"]["rows"], pipeline["reduced"]["cols"]
    )
    rust = json.loads(Path(path).read_text())
    rust_points = np.asarray(rust["data"], dtype=np.float64).reshape(rust["rows"], rust["cols"])
    ari_rust = adjusted_rand(hdbscan_labels(rust_points), topics)
    ari_py = adjusted_rand(hdbscan_labels(reduced), topics)
    print(f"HDBSCAN(min_cluster_size=10) ARI against BERTopic's topics: "
          f"Rust output {ari_rust:.4f}; umap-learn output {ari_py:.4f}")

    docs32 = load_dense(json.loads((SHARED / "embeddings.json").read_text())["embeddings"], SHARED)
    seeds = [1, 2, 3, 4, 5]
    aris = []
    for seed in seeds:
        emb = UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine", random_state=seed).fit_transform(docs32)
        aris.append(adjusted_rand(hdbscan_labels(emb), topics))
    print("umap-learn seeds " + ", ".join(f"{s}: {a:.4f}" for s, a in zip(seeds, aris))
          + f"; mean {np.mean(aris):.4f}")


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--hdbscan-check":
        hdbscan_check(sys.argv[2])
        return
    OUT.mkdir(parents=True, exist_ok=True)
    emb = json.loads((SHARED / "embeddings.json").read_text())
    docs32 = load_dense(emb["embeddings"], SHARED)  # float32, as BERTopic passes them to UMAP
    docs = docs32.astype(np.float64)
    vocab = json.loads((SHARED / "vocab_embeddings.json").read_text())
    words32 = load_dense(vocab["embeddings"], SHARED)
    pipeline = json.loads((SHARED / "pipeline.json").read_text())
    reduced_pipeline = np.asarray(pipeline["reduced"]["data"], dtype=np.float64).reshape(
        pipeline["reduced"]["rows"], pipeline["reduced"]["cols"]
    )

    rng = np.random.default_rng(SEED)
    held = np.sort(rng.choice(words32.shape[0], size=N_HELD_OUT, replace=False))
    held_words = words32[held]
    held64 = held_words.astype(np.float64)

    # umap-learn: BERTopic's UMAP settings (bertopic 0.17.4 default is UMAP(n_neighbors=15,
    # n_components=5, min_dist=0.0, metric="cosine", random_state=None); the pipeline
    # fixture sets random_state=42).
    umap = UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine", random_state=SEED)
    fit_emb = umap.fit_transform(docs32)
    transformed = umap.transform(held_words)
    # Training documents transformed by umap-learn: how often each lands nearest its own fitted point.
    own = umap.transform(docs32)
    d = ((own[:, None, :] - fit_emb[None, :, :]) ** 2).sum(-1)
    own_nearest = float(np.mean(np.argmin(d, axis=1) == np.arange(len(docs32))))
    # The same without umap-learn's shortcut for an input equal to its training data: all
    # but the last document, so the algorithm itself places each point.
    subset = docs32[:-1]
    sub = umap.transform(subset)
    d_sub = ((sub[:, None, :] - fit_emb[None, :, :]) ** 2).sum(-1)
    subset_self_nearest = float(np.mean(np.argmin(d_sub, axis=1) == np.arange(len(subset))))
    refit_gap = float(np.max(np.abs(fit_emb - reduced_pipeline)))
    print(f"umap-learn refit vs pipeline.json reduced: max abs diff {refit_gap:.3g}")

    (OUT / "umap_transform.json").write_text(
        json.dumps(
            {
                "settings": {"n_neighbors": 15, "n_components": 5, "min_dist": 0.0,
                             "metric": "cosine", "random_state": SEED,
                             "umap_learn": "0.6.0"},
                "fit_source": "shared/embeddings.json (240 documents, float32)",
                "held_out_indices": [int(i) for i in held],
                "held_out_source": "shared/vocab_embeddings.json",
                "fit_refit_max_abs_diff_vs_pipeline": refit_gap,
                "transform": dense(transformed),
                "training_own_nearest_fraction": own_nearest,
                "training_subset_self_nearest_fraction": subset_self_nearest,
                "training_subset_transform": dense(sub),
            }
        )
    )

    pca = PCA(n_components=5, svd_solver="full").fit(docs)
    pca_docs = pca.transform(docs)
    pca_words = pca.transform(held64)
    (OUT / "pca.json").write_text(
        json.dumps(
            {
                "settings": {"n_components": 5, "svd_solver": "full", "sklearn": "PCA"},
                "components": dense(pca.components_),
                "mean": [float(x) for x in pca.mean_],
                "explained_variance": [float(x) for x in pca.explained_variance_],
                "transform_documents": dense(pca_docs),
                "held_out_indices": [int(i) for i in held],
                "transform_held_out": dense(pca_words),
            }
        )
    )

    scores = {
        "k": K,
        "metric": "cosine",
        "umap_pipeline": float(trustworthiness(docs, reduced_pipeline, n_neighbors=K, metric="cosine")),
        "umap_refit": float(trustworthiness(docs, fit_emb.astype(np.float64), n_neighbors=K, metric="cosine")),
        "pca": float(trustworthiness(docs, pca_docs, n_neighbors=K, metric="cosine")),
    }
    (OUT / "trustworthiness.json").write_text(json.dumps(scores, indent=1))
    print(json.dumps(scores, indent=1))


if __name__ == "__main__":
    main()
