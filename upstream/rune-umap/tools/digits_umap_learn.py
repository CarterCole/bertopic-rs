"""umap-learn 0.6.0 (legacy pipeline) on scikit-learn's digits, seeds 1-N (default 10), with the
probe's settings; embeddings written as CSV beside the Rust ones."""
import sys, time, warnings
import numpy as np
from sklearn.datasets import load_digits
from umap import UMAP
warnings.filterwarnings("ignore")
out = sys.argv[1]
last_seed = int(sys.argv[2]) if len(sys.argv) > 2 else 10
X = load_digits().data.astype(np.float32)
times = []
for seed in range(1, last_seed + 1):
    t = time.perf_counter()
    emb = UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric="euclidean",
               random_state=seed, compatibility_layout=True).fit_transform(X)
    times.append(time.perf_counter() - t)
    np.savetxt(f"{out}/umap-learn_seed{seed}.csv", emb, delimiter=",", fmt="%.9f")
print("umap-learn fit seconds (after the first, which compiles):", np.mean(times[1:]))
