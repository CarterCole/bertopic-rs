//! Dimensionality reduction, implementing [`Reducer`](crate::Reducer): BERTopic's
//! `bertopic.dimensionality` and its default, umap-learn's `UMAP`.
//!
//! - `Umap` (feature `umap`): UMAP with BERTopic's defaults (`n_neighbors = 15`, `n_components = 5`,
//!   `min_dist = 0.0`, cosine metric), seeded, with umap-learn's `transform` for new
//!   points.
//! - [`Pca`]: principal component analysis to `n_components`, with `transform`.
//! - [`Identity`]: no reduction (BERTopic's `BaseDimensionalityReduction`).
//!
//! # The UMAP fit: a vendored, patched rune-umap
//!
//! The fit is rune-umap 0.2.2, vendored as the private module `src/dimensionality/rune_umap` (MIT; see its `LICENSE`,
//! `README.md` and `CHANGES.md`). It was chosen because it is the only surveyed crate with
//! a seed, cosine, `min_dist` and a `transform` together, with light dependencies (rayon,
//! thiserror, rune-ml-core) and an MSRV of Rust 1.88, this crate's floor. Others: holomap
//! (no transform), manifolds-rs (transform only via its `burn` parametric model),
//! umap-rs (no seed, no cosine, no transform), fast-umap (its seed is fixed at 9999),
//! annembed (no seed).
//!
//! The vendored copy is patched so that the graph and layout follow umap-learn 0.6.0's
//! legacy pipeline (the one the reference fixtures use; `CHANGES.md` lists each change).
//! The graph: the kNN counts the point itself among `n_neighbors`, the smoothing skips
//! that self column and floors its bandwidth, self edges carry no weight, and edges below
//! `max / n_epochs` are pruned; it then matches umap-learn's edge for edge, weights within
//! 4e-7 (`src/dimensionality/spectral_parity.rs`). The initialisation is a port of umap-learn's
//! `spectral_layout` and scaling; it spans scipy's eigenvectors to 1.3e-4 rad. The SGD
//! samples both directions of every edge with umap-learn's negative-sample schedule and
//! learning-rate decay. Its `fit_ab` matches umap-learn's curve fit to about 1e-6.
//!
//! # The transform: umap-learn's, in this crate
//!
//! The `transform` of `Umap` (its `Reducer` impl) is this crate's own port (`src/dimensionality/transform.rs`) of umap-learn 0.6.0's
//! legacy transform, which keeps the training points: each new point's 15 nearest
//! training points by cosine distance, fuzzy memberships to them (`smooth_knn_dist` at
//! local connectivity 0), an initial position from those memberships (exactly the
//! neighbour's position when a membership is 1), pruning below `max / 100`, and 100 epochs
//! of the legacy SGD that moves only the new points, at a quarter of the fit's learning
//! rate. An input equal to the training data returns the fitted embedding, as umap-learn
//! does. Negative samples come from the port's own generator, so placements differ from
//! umap-learn's draws but have the same distribution.
//!
//! # Parity numbers
//!
//! Reference: umap-learn 0.6.0 with BERTopic's settings on the 240 documents in
//! `fixtures/shared/embeddings.json` (all-MiniLM-L6-v2, 384-d). UMAP is not
//! bit-reproducible across implementations, so the tests check structure. Figures are from
//! `tests/reduce_parity.rs` and the transform unit tests; the ARI is from the Python check
//! described below.
//!
//! - **15-nearest-neighbour overlap** of the fit with umap-learn's output (Euclidean, mean
//!   fraction shared): **0.877** (test floor 0.85). Against the input cosine neighbourhoods:
//!   0.544 for Rust, 0.556 for umap-learn.
//! - **Trustworthiness** (k = 15, cosine in the input): **0.910**; umap-learn **0.912**;
//!   PCA(5) **0.833** (test floor 0.90). The score agrees with sklearn's on umap-learn's
//!   output to 1e-4 before it is used on the Rust output.
//! - **HDBSCAN ARI** against BERTopic's topics (Python `hdbscan`, `min_cluster_size = 10`),
//!   for seeds 1 to 5: Rust **0.589, 0.611, 0.656, 0.472, 0.520** (mean **0.570**);
//!   umap-learn **0.646, 0.611, 0.575, 0.625, 0.509** (mean **0.593**). Five seeds are
//!   too few to compare (standard deviation about 0.1 per seed): over seeds 1 to 50
//!   without 42 (umap-learn's seed 42 is BERTopic's reference run, ARI 1), Rust **0.562**,
//!   umap-learn **0.578**, a difference of 0.016 with a standard error of 0.021. Before
//!   the SGD and initialisation patches, Rust scored 0.442 on the same seeds. umap-learn
//!   with random instead of spectral initialisation scores 0.576, so the start matters
//!   little here. Reproduce with `pyref/bertopic-reduce.py --hdbscan-check` on the file
//!   written by the ignored test `write_umap_output_for_hdbscan_check`.
//! - **Determinism**: the same seed gives bit-identical embeddings and transforms (tested);
//!   a different seed changes the output (tested).
//! - **Transform, on this crate's fit**: 100 held-out vocabulary embeddings, 15-NN overlap
//!   with their input neighbours **0.433** (umap-learn 0.449 on its own fit; floor 0.42).
//!   Training documents transformed as one batch return to their own points, **1.000**
//!   (umap-learn 1.000 through the same shortcut; floor 0.95). Without the shortcut (239
//!   documents), **0.703** (umap-learn **0.686**; floor 0.65).
//! - **Transform, on umap-learn's fit** (unit test
//!   `port_on_umap_learns_fit_agrees_with_umap_learns_transform`): held-out 15-NN overlap
//!   **0.449**, the mean over seeds 42 to 46 (umap-learn 0.449; range 0.444 to 0.453);
//!   the 239-document self-nearest fraction **0.682** (umap-learn 0.686). The median
//!   difference between this port's placements and umap-learn's is 0.160, against 0.154
//!   between two seeds of this port, so the difference is the sampling noise.
//! - **Run time** on the 240 documents: a UMAP fit takes about 165 ms (the spectral
//!   initialisation 2.5 ms of it; the SGD samples every edge from both ends, as
//!   umap-learn's does); PCA(5) about 130 ms (`fit_time_on_240_documents`, ignored by
//!   default).
//!
//! PCA matches scikit-learn's `PCA(n_components=5, svd_solver="full")`: components (same
//! signs, `svd_flip` convention) within 1e-4, mean and explained variance within 1e-6
//! relative, and the transforms of the documents and of the held-out words identical at
//! the crate's f32 precision.
//!
//! # Gaps against umap-learn
//!
//! - **Random streams.** The SGD's negative samples and the initial noise come from
//!   rune-umap's xorshift generator, not NumPy's `RandomState` and umap-learn's per-vertex
//!   `tau_rand` states, and the layout is computed in f64 where umap-learn's is f32. So a
//!   seed gives a different embedding from umap-learn's with the same seed, drawn from the
//!   same distribution as far as the ARI over 49 seeds can tell.
//! - **Neighbour search** is exact brute force in both the fit (up to 4,096 rows) and the
//!   transform. umap-learn uses pynndescent, which is approximate for large inputs.
//! - **Not exposed**: `init` other than spectral or random, `spread`, `n_epochs` and the
//!   other fit options (umap-learn's defaults are in use), densMAP and supervised modes,
//!   and any metric other than cosine. The seed is required, so there is no unseeded fit.
//! - **Precision**: computed in f64 and returned as the crate's f32 [`Matrix`](crate::Matrix).
//!
//! PCA has no `svd_solver` or whitening options. It eigendecomposes the d x d covariance
//! matrix in O(d³) time, which is fine for embedding widths (384 to 1,024) but not for
//! very wide inputs.

mod identity;
mod pca;
// The vendored rune-umap stays whole, so it remains a readable diff against upstream; its
// API is wider than `Umap` uses (kNN helpers, supervised modes, trustworthiness).
#[cfg(feature = "umap")]
#[allow(dead_code, unused_imports)]
mod rune_umap;
#[cfg(all(test, feature = "umap"))]
mod spectral_parity;
#[cfg(feature = "umap")]
mod transform;
#[cfg(feature = "umap")]
mod umap;

pub use identity::Identity;
pub use pca::Pca;
#[cfg(feature = "umap")]
pub use umap::Umap;
