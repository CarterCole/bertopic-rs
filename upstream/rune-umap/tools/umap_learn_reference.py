"""Reference fuzzy graph and smoothing values from umap-learn 0.6.0 for the rune-umap patch tests."""
import warnings
import numpy as np
from umap.umap_ import fuzzy_simplicial_set, smooth_knn_dist

warnings.filterwarnings("ignore")
rng = np.random.default_rng(7)
X = np.round(rng.uniform(0, 10, size=(10, 3)), 1)
K = 4
D = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1))
order = np.argsort(D, axis=1, kind="stable")
# check: no tie at the k-th boundary and self first
for i in range(len(X)):
    assert order[i, 0] == i
    srt = np.sort(D[i])
    assert len(set(np.round(srt[:K + 1], 9))) == K + 1, (i, srt[:K + 1])
idx = order[:, :K].astype(np.int64)
dst = np.take_along_axis(D, idx, axis=1)
G, sig, rho = fuzzy_simplicial_set(X, K, np.random.RandomState(0), "euclidean",
                                   knn_indices=idx, knn_dists=dst)[:3]
G = G.tocoo()
print("points:")
for r in X:
    print("    vec![" + ", ".join(f"{v:.1f}" for v in r) + "],")
print("edges (i<j):")
for i, j, w in sorted(zip(G.row, G.col, G.data)):
    if i < j:
        print(f"    ({i}, {j}, {w:.9}),")
print("sigmas", sig.tolist())
print("rhos", rho.tolist())
# MIN_K_DIST_SCALE cases: row 0 has rho > 0 and three neighbours tied at rho; row 1 is all duplicates.
d = np.array([[0.0, 1.0, 1.0, 1.0, 5.0], [0.0, 0.0, 0.0, 0.0, 0.0]])
s, r = smooth_knn_dist(d, 5.0)
print("floor sigmas", [repr(float(x)) for x in s], "rhos", r.tolist(), "global mean", d.mean())
