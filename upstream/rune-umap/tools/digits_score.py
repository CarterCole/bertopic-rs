"""Scores the digits embeddings: HDBSCAN(min_cluster_size=10) ARI against the digit
labels (as pyref/bertopic-reduce.py scores BERTopic's topics), its noise share, and
trustworthiness (k=10), per label over seeds 1-N (default 10)."""
import sys, glob, os
import numpy as np
from hdbscan import HDBSCAN
from sklearn.datasets import load_digits
from sklearn.manifold import trustworthiness
from sklearn.metrics import adjusted_rand_score
d = load_digits()
emb_dir = sys.argv[1]
last_seed = int(sys.argv[2]) if len(sys.argv) > 2 else 10
labels = sorted({os.path.basename(p).rsplit("_seed", 1)[0] for p in glob.glob(f"{emb_dir}/*_seed*.csv")})
print("label\tARI mean\tARI sd\tARI min\tnoise\ttrust k=10")
for lab in labels:
    aris, noise, tw = [], [], []
    for seed in range(1, last_seed + 1):
        e = np.loadtxt(f"{emb_dir}/{lab}_seed{seed}.csv", delimiter=",")
        c = HDBSCAN(min_cluster_size=10, metric="euclidean", cluster_selection_method="eom").fit_predict(e)
        aris.append(adjusted_rand_score(d.target, c))
        noise.append(np.mean(c == -1))
        tw.append(trustworthiness(d.data, e, n_neighbors=10))
    print(f"{lab}\t{np.mean(aris):.3f}\t{np.std(aris, ddof=1):.3f}\t{np.min(aris):.3f}\t{np.mean(noise):.3f}\t{np.mean(tw):.4f}")
