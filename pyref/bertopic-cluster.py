"""Reference outputs for bertopic-cluster: hdbscan 0.8.44 on the shared `reduced` embeddings.

Run from the repository root:  .venv/bin/python pyref/bertopic-cluster.py

Reads fixtures/shared/pipeline.json (the UMAP output `reduced`) and writes, under
fixtures/bertopic-cluster/:

  full.json     hdbscan fitted on all 240 rows, as BERTopic fits it
                (min_cluster_size=10, euclidean, eom): its single-linkage tree,
                condensed tree, labels and probabilities, plus the labels from
                algorithm="generic" (scipy MST), to show how much the labels depend on
                MST tie-breaking.
  heldout.json  hdbscan fitted on the first 200 rows, with the same tree and labels, the
                prediction core distances, and approximate_predict of the other 40 rows.
  duplicates.json  hdbscan fitted on the 240 rows with the first 40 repeated three times:
                exact duplicates give zero distances, infinite lambdas and many tied MST
                edges, so the tree and probabilities are checked on that too.

Matrices are row-major lists. Lambdas and probabilities are finite (checked).
"""

import json
import pathlib

import numpy as np
from hdbscan import HDBSCAN, approximate_predict

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "fixtures" / "bertopic-cluster"
SHARED = ROOT / "fixtures" / "shared" / "pipeline.json"
MIN_CLUSTER_SIZE = 10
TRAIN_ROWS = 200


def finite(values):
    arr = np.asarray(values, dtype=np.float64)
    assert np.isfinite(arr).all(), "non-finite value in reference output"
    return [float(x) for x in arr]


def fit(X, algorithm="best"):
    return HDBSCAN(
        min_cluster_size=MIN_CLUSTER_SIZE,
        metric="euclidean",
        cluster_selection_method="eom",
        algorithm=algorithm,
        prediction_data=True,
    ).fit(X)


def tree_json(h):
    t = h.condensed_tree_.to_numpy()
    return {
        "parent": [int(x) for x in t["parent"]],
        "child": [int(x) for x in t["child"]],
        "lambda_val": finite(t["lambda_val"]),
        "child_size": [int(x) for x in t["child_size"]],
    }


def linkage_json(h):
    return [[float(x) for x in row] for row in h.single_linkage_tree_.to_numpy()]


def ints(values):
    return [int(x) for x in values]


def main():
    shared = json.loads(SHARED.read_text())
    r = shared["reduced"]
    X = np.asarray(r["data"], dtype=np.float64).reshape(r["rows"], r["cols"])
    OUT.mkdir(parents=True, exist_ok=True)

    full = fit(X)
    generic = fit(X, algorithm="generic")
    (OUT / "full.json").write_text(
        json.dumps(
            {
                "min_cluster_size": MIN_CLUSTER_SIZE,
                "min_samples": MIN_CLUSTER_SIZE,
                "data": {"rows": int(X.shape[0]), "cols": int(X.shape[1]), "data": finite(X.ravel())},
                "single_linkage": linkage_json(full),
                "condensed_tree": tree_json(full),
                "labels": ints(full.labels_),
                "probabilities": finite(full.probabilities_),
                "generic_labels": ints(generic.labels_),
            }
        )
    )

    train, held = X[:TRAIN_ROWS], X[TRAIN_ROWS:]
    h = fit(train)
    labels, probs = approximate_predict(h, held)
    (OUT / "heldout.json").write_text(
        json.dumps(
            {
                "min_cluster_size": MIN_CLUSTER_SIZE,
                "min_samples": MIN_CLUSTER_SIZE,
                "train": {"rows": int(train.shape[0]), "cols": int(train.shape[1]), "data": finite(train.ravel())},
                "held_out": {"rows": int(held.shape[0]), "cols": int(held.shape[1]), "data": finite(held.ravel())},
                "single_linkage": linkage_json(h),
                "condensed_tree": tree_json(h),
                "labels": ints(h.labels_),
                "probabilities": finite(h.probabilities_),
                "prediction_core_distances": finite(h.prediction_data_.core_distances),
                "predicted_labels": ints(labels),
                "predicted_probabilities": finite(probs),
            }
        )
    )
    dup = np.vstack([X, X[:40], X[:40], X[:40]])
    h_dup = fit(dup)
    (OUT / "duplicates.json").write_text(
        json.dumps(
            {
                "min_cluster_size": MIN_CLUSTER_SIZE,
                "min_samples": MIN_CLUSTER_SIZE,
                "data": {"rows": int(dup.shape[0]), "cols": int(dup.shape[1]), "data": finite(dup.ravel())},
                "single_linkage": linkage_json(h_dup),
                "condensed_tree": tree_json(h_dup),
                "labels": ints(h_dup.labels_),
                "probabilities": finite(h_dup.probabilities_),
            }
        )
    )
    print(
        f"full: {len(set(full.labels_)) - (-1 in full.labels_)} clusters, "
        f"{(full.labels_ == -1).sum()} noise; generic differs in "
        f"{(full.labels_ != generic.labels_).sum()} labels"
    )
    print(f"heldout: {(h.labels_ == -1).sum()} noise on first {TRAIN_ROWS} rows; predicted {len(labels)} held-out rows")


if __name__ == "__main__":
    main()
