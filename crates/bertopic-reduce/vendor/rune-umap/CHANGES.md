# Changes to rune-umap 0.2.2 (vendored)

Made so that the fitted graph and layout follow umap-learn 0.6.0's legacy
(`compatibility_layout=True`) pipeline, which the reference fixtures use.

1. **kNN counts the point itself** (`lib.rs`, `try_fit`, `with_self`). umap-learn's
   `n_neighbors` includes the point (its first neighbour, at distance 0), so the search
   now returns `n_neighbors - 1` other points and prepends the point.
2. **Smoothing** (`graph.rs`, `smooth_knn_distances`). The bandwidth sum skips the first
   column (the point itself), as umap-learn's `smooth_knn_dist` does; the bandwidth is
   floored at `1e-3` times the mean distance (the row's, or the graph's when the nearest
   non-zero distance is zero), as `MIN_K_DIST_SCALE`.
3. **Self edges carry no weight** (`graph.rs`, `directed_weights`), as umap-learn's
   `compute_membership_strengths` sets them to zero.
4. **Learning-rate schedule** (`layout.rs`, `optimize`). Epochs 0 and 1 use the initial
   rate, then it decays linearly; the previous schedule decayed one epoch early.

5. **A unit test follows change 1** (`lib.rs`, `spectral_init_on_ring_is_not_alternating`).
   Its ring needs two neighbours per point, which is now `n_neighbors(3)`.

Not changed: `fit_ab` (matches umap-learn's `find_ab_params` to about 1e-6 at
`min_dist=0`, `spread=1`), the spectral initialisation, the SGD core, and the upstream
`try_transform` (bertopic-reduce's `transform` module replaces it).

Removed from the package: the binary (`main.rs`), the tests, the `cli` feature and the
dev-dependencies, none of which the library needs.
