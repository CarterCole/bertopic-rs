# Changes to rune-umap 0.2.2 (vendored)

Made so that the fitted graph and layout follow umap-learn 0.6.0's legacy
(`compatibility_layout=True`) pipeline, which the reference fixtures use.

1. **kNN counts the point itself** (`lib.rs`, `graph_stage`, `with_self`). umap-learn's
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

6. **Pruning** (`lib.rs`, `graph_stage`). Edges lighter than `max_weight / n_epochs`
   (`/ default_epochs` when `n_epochs <= 10`) are dropped before the initialisation, as
   umap-learn's `simplicial_set_embedding` does. The SGD never sampled them anyway.
7. **Spectral initialisation is umap-learn's** (new `spectral.rs`, replacing
   `layout::spectral_init` and `is_connected`). The upstream version ran 300 steps of
   power iteration on `(I + A) / 2` with Gram–Schmidt deflation from random starts,
   scaled each column to `[−10, 10]` by its largest `|x|`, and fell back to random
   initialisation on any disconnected graph. On the 240 shared documents its subspace
   was right in four directions but 0.114 rad off in the fifth (eigenvectors 5 and 6 were
   not separated), and columns 3 and 4 were mixed (|cos| 0.95). The port follows
   `umap.spectral.spectral_layout`:
   - eigenvectors `1..=dim` of `L = I − D^(−1/2) W D^(−1/2)` in ascending order of
     eigenvalue, the trivial one skipped, from thick-restart Lanczos on `I − L` started
     from `ones` (scipy's `eigsh(L, which="SM", v0=ones)`), with a dense Jacobi solve for
     graphs of at most 48 vertices. A second, deflated solve from a random start checks
     for an eigenvalue the first missed (repeated eigenvalues, or eigenvectors orthogonal
     to `ones` on a symmetric graph); on real data it finds none. Each eigenvector's
     largest entry is made positive (scipy's signs are arbitrary);
   - a disconnected graph is laid out as `multi_component_layout` does: components at
     `±e_c`, or at a spectral embedding of their centroids (scikit-learn's
     `SpectralEmbedding` of `exp(−d²)`) when there are more than `2·dim`, each laid out
     spectrally (or with noise, if smaller than `2·dim`) within half the distance to the
     nearest other component;
   - uniform noise in `[−10, 10]` where umap-learn falls back to it (fewer than `dim + 1`
     vertices, or an eigensolver that does not converge to scipy's `tol=1e-4`);
   - then `noisy_scale_coords`: scaled so the largest `|x|` is 10, plus `N(0, 1e-4)`
     noise; and, for spectral or random initialisation alike, each column min-max scaled
     to `[0, 10]`, as the legacy pipeline does before the SGD.
   Tested against scipy in bertopic-rs's `src/dimensionality/spectral_parity.rs`.
8. **The SGD walks both directions of every edge** (`layout.rs`, `optimize`). umap-learn's
   legacy SGD iterates the symmetric graph in COO order, so each undirected edge is
   sampled from both ends, attracting both points each time and repelling the head.
   Upstream sampled each edge once and repelled only its lower-indexed end, which gave
   half the attraction and an index-dependent share of the repulsion.
9. **Negative-sample schedule** (`layout.rs`, `optimize`). As umap-learn: an edge sampled
   at epoch `e` draws `floor((e − next_negative) / (eps / negative_sample_rate))`
   negatives (four on its first sample at the default rate, then five), from all `n`
   points, skipping a draw of the head itself. Upstream drew exactly
   `negative_sample_rate`, redrawing the head.
10. **The graph and initial layout are public** (`lib.rs`, `Umap::try_graph`,
    `Umap::try_initial_layout`), for the parity tests.
11. **Folded into bertopic-rs as a private module** (`src/dimensionality/rune_umap`).
    `src/lib.rs` became `mod.rs`; `crate::` paths became
    `crate::dimensionality::rune_umap::`; the doc examples, which name the `rune_umap`
    crate, are marked `text` rather than compiled; and the module is declared with
    `allow(dead_code, unused_imports)`, since bertopic-rs uses only part of its API.
    No code changed.

Changes 8 and 9 close the cluster-structure gap. On the 240 shared documents, HDBSCAN
(`min_cluster_size=10`) agrees with BERTopic's topics at a mean ARI of 0.562 over seeds
1–50 (seed 42 left out, as it is the reference run), against 0.578 for umap-learn's own
output and 0.442 before these changes. Change 7 alone did not move it (0.439 against
0.458 over seeds 1–20); umap-learn's own random initialisation scores the same as its
spectral one (0.576 against 0.578).

Not changed: `fit_ab` (matches umap-learn's `find_ab_params` to about 1e-6 at
`min_dist=0`, `spread=1`), the attractive and repulsive gradients, and the upstream
`try_transform` (bertopic-rs's `dimensionality::transform` module replaces it). The random streams
differ from umap-learn's (one xorshift generator, not NumPy's plus one per vertex), and
the arithmetic is f64 where umap-learn's layout is f32.

Removed from the package: the binary (`main.rs`), the tests, the `cli` feature and the
dev-dependencies, none of which the library needs. Change 7 also removes upstream's two
`layout.rs` unit tests of the power iteration; `spectral.rs` has its own.
