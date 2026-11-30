"""umap-learn 0.6.0's spectral initialisation on the 240 shared documents, for
bertopic-reduce's vendored rune-umap to check its own against.

Run from the repository root:  .venv/bin/python -P pyref/bertopic-reduce-spectral.py

Loads only fixtures/shared/embeddings.json. Fits umap-learn with BERTopic's settings
(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine", random_state=42; the
legacy compatibility_layout pipeline) and records, by wrapping umap-learn's own
functions during that fit:

  graph               the fuzzy graph as simplicial_set_embedding hands it to
                      spectral_layout: pruned below max / n_epochs, upper triangle
  spectral            spectral_layout's output, 240 x 5: eigenvectors 1..5 of the
                      normalised Laplacian I - D^-1/2 W D^-1/2 from scipy's eigsh
                      (which="SM", tol=1e-4, v0=ones, ncv=max(2k+1, sqrt(n)))
  initial_embedding   the layout the SGD starts from: spectral, scaled so the
                      largest |x| is 10, cast to float32, plus N(0, 1e-4) noise,
                      then each column min-max scaled to [0, 10]
  sgd_edges           how the legacy SGD sees the graph: both directions of every
                      edge, in row-major order

It also solves the same Laplacian densely (numpy eigh) to show how far eigsh's
tolerance leaves its vectors from the exact eigenvectors. Writes
fixtures/bertopic-reduce/spectral.json.
"""

import json
import pathlib

import numpy as np
import scipy.linalg
import scipy.sparse
import scipy.sparse.csgraph
import umap
import umap.umap_ as umap_mod
from umap import UMAP

ROOT = pathlib.Path(__file__).resolve().parent.parent
SHARED = ROOT / "fixtures" / "shared"
OUT = ROOT / "fixtures" / "bertopic-reduce"
SEED = 42
DIM = 5


def load_dense(obj, base):
    if "f32_file" in obj:
        raw = np.fromfile(base / obj["f32_file"], dtype="<f4")
        return raw.reshape(obj["rows"], obj["cols"])
    return np.asarray(obj["data"], dtype=np.float64).reshape(obj["rows"], obj["cols"])


def dense(m):
    m = np.asarray(m, dtype=np.float64)
    return {"rows": int(m.shape[0]), "cols": int(m.shape[1]), "data": [float(x) for x in m.ravel()]}


def principal_angles(a, b):
    """Principal angles (radians, ascending) between the column spaces of a and b."""
    qa, _ = np.linalg.qr(a)
    qb, _ = np.linalg.qr(b)
    s = np.clip(np.linalg.svd(qa.T @ qb, compute_uv=False), -1.0, 1.0)
    return np.sort(np.arccos(s))


def main():
    emb = json.loads((SHARED / "embeddings.json").read_text())
    docs32 = load_dense(emb["embeddings"], SHARED)  # float32, as BERTopic passes them to UMAP

    captured = {}
    original_spectral = umap_mod.spectral_layout
    original_optimize = umap_mod.optimize_layout_euclidean

    def spectral_spy(data, graph, dim, random_state, **kwargs):
        captured["graph"] = graph.copy()
        out = original_spectral(data, graph, dim, random_state, **kwargs)
        captured["spectral"] = np.array(out, dtype=np.float64)
        return out

    def optimize_spy(head_embedding, tail_embedding, head, tail, n_epochs, n_vertices,
                     epochs_per_sample, *args, **kwargs):
        captured["init"] = np.array(head_embedding, dtype=np.float64)
        captured["head"] = np.array(head)
        captured["tail"] = np.array(tail)
        captured["epochs_per_sample"] = np.array(epochs_per_sample)
        return original_optimize(head_embedding, tail_embedding, head, tail, n_epochs,
                                 n_vertices, epochs_per_sample, *args, **kwargs)

    umap_mod.spectral_layout = spectral_spy
    umap_mod.optimize_layout_euclidean = optimize_spy
    try:
        UMAP(n_neighbors=15, n_components=DIM, min_dist=0.0, metric="cosine",
             random_state=SEED, compatibility_layout=True).fit(docs32)
    finally:
        umap_mod.spectral_layout = original_spectral
        umap_mod.optimize_layout_euclidean = original_optimize

    graph = captured["graph"].tocsr()
    n = graph.shape[0]
    n_comp, _ = scipy.sparse.csgraph.connected_components(graph)

    # The Laplacian exactly as _spectral_layout builds it, then eigsh as it calls it.
    sqrt_deg = np.sqrt(np.asarray(graph.sum(axis=0)).squeeze())
    dinv = scipy.sparse.spdiags(1.0 / sqrt_deg, 0, n, n)
    lap = scipy.sparse.identity(n, dtype=np.float64) - dinv * graph * dinv
    k = DIM + 1
    ncv = max(2 * k + 1, int(np.sqrt(n)))
    vals, vecs = scipy.sparse.linalg.eigsh(lap, k, which="SM", ncv=ncv, tol=1e-4,
                                           v0=np.ones(n), maxiter=n * 5)
    order = np.argsort(vals)
    vals, vecs = vals[order], vecs[:, order]
    assert np.array_equal(vecs[:, 1:k], captured["spectral"]), "eigsh rerun differs from the fit's"

    dvals, dvecs = scipy.linalg.eigh(lap.toarray())
    angles_vs_exact = principal_angles(captured["spectral"], dvecs[:, 1:k])
    residuals = [float(np.linalg.norm(lap @ vecs[:, i] - vals[i] * vecs[:, i])) for i in range(k)]

    # The SGD's edge list: both directions, row-major (COO after sum_duplicates).
    head, tail = captured["head"], captured["tail"]
    coo = graph.tocoo()
    both_directions = bool(np.all(np.isin(head * n + tail, coo.row * n + coo.col))
                           and len(head) == coo.nnz)

    upper = scipy.sparse.triu(graph, k=1).tocoo()
    init = captured["init"]
    spectral = captured["spectral"]
    expansion = 10.0 / np.abs(spectral).max()

    result = {
        "settings": {"n_neighbors": 15, "n_components": DIM, "min_dist": 0.0,
                     "metric": "cosine", "random_state": SEED, "umap_learn": umap.__version__,
                     "compatibility_layout": True, "n_epochs": 500},
        "source": "shared/embeddings.json (240 documents, float32)",
        "n_connected_components": int(n_comp),
        "graph": {"n": int(n), "rows": upper.row.tolist(), "cols": upper.col.tolist(),
                  "weights": [float(w) for w in upper.data]},
        "eigsh": {"which": "SM", "k": k, "ncv": ncv, "tol": 1e-4, "v0": "ones",
                  "maxiter": n * 5,
                  "eigenvalues": [float(v) for v in vals],
                  "residual_norms": residuals},
        "dense_eigenvalues": [float(v) for v in dvals[:16]],
        "principal_angles_eigsh_vs_dense": [float(a) for a in angles_vs_exact],
        "spectral": dense(spectral),
        "spectral_expansion": float(expansion),
        "initial_embedding": dense(init),
        "sgd_edges": {"count": int(len(head)), "both_directions": both_directions,
                      "undirected_edges": int(upper.nnz),
                      "max_epochs_per_sample": float(captured["epochs_per_sample"].max())},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "spectral.json").write_text(json.dumps(result))

    print(f"graph: n={n}, undirected edges={upper.nnz}, components={n_comp}")
    print("eigsh eigenvalues:", np.array2string(vals, precision=6))
    print("dense eigenvalues:", np.array2string(dvals[:12], precision=6))
    print("eigsh residual norms:", np.array2string(np.array(residuals), precision=2))
    print("principal angles eigsh vs dense (rad):", np.array2string(angles_vs_exact, precision=2))
    for i in range(1, k):
        c = abs(float(vecs[:, i] @ dvecs[:, i]))
        print(f"  eigenvector {i}: |cos| with dense = {c:.6f}")
    print(f"spectral max |x| = {np.abs(spectral).max():.4f}, expansion {expansion:.3f}")
    print(f"initial embedding: per-column min {init.min(0)}, max {init.max(0)}")
    print(f"SGD edges: {len(head)} (both directions of {upper.nnz}: {both_directions})")


if __name__ == "__main__":
    main()
