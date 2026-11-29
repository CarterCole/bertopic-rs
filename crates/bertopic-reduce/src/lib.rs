//! Dimensionality reduction, implementing `bertopic_core::Reducer`.
//!
//! - [`Umap`]: UMAP with BERTopic's defaults (`n_neighbors = 15`, `n_components = 5`,
//!   `min_dist = 0.0`, cosine metric), seeded, with `transform` for new points.
//! - [`Pca`]: principal component analysis to `n_components`, with `transform`.
//! - [`Identity`]: no reduction (BERTopic's `BaseDimensionalityReduction`).
//!
//! # Choice of UMAP crate
//!
//! Wanted: a seed, the cosine metric, `min_dist`, `transform` for new points, and a
//! maintained crate with light dependencies. Surveyed on the registry (versions as
//! published; source read where noted):
//!
//! | crate | seed | cosine | `min_dist` | `transform` | notes |
//! |---|---|---|---|---|---|
//! | **rune-umap 0.2.2** | yes (`random_seed`) | yes | yes | yes | chosen |
//! | holomap 0.3.1 | yes (required) | yes | yes | no | deterministic and bit-identical; fit only |
//! | manifolds-rs 0.10.2 | yes | yes | yes | parametric model only | `transform` needs the optional `burn` stack; heavy tree (faer, ann-search-rs) |
//! | fast-umap 1.6.0 | no (fixed at 9999 inside) | | | yes (burn tensors) | burn and optional wgpu/cubecl stack |
//! | umap-rs 0.4.5 | no | no (custom metrics only) | yes | no | needs precomputed kNN and a caller-supplied initialisation; parallel SGD, so not reproducible |
//! | annembed 0.1.6 | no | | | | no seed field; BLAS and hnsw_rs dependencies |
//!
//! rune-umap is the only one with a seed, cosine, `min_dist` and `transform` together.
//! Its dependencies are rayon, thiserror and rune-ml-core, and its MSRV is Rust 1.88
//! (the workspace floor). Its `transform` follows umap-learn's scheme (each new point is
//! placed at its neighbours' weighted centroid, then only the new points are optimised),
//! but with inverse-distance weights rather than umap-learn's fuzzy memberships. That
//! difference is the main gap below.
//!
//! # Parity with umap-learn
//!
//! Reference: umap-learn 0.6.0 with BERTopic's settings on the 240 documents in
//! `fixtures/shared/embeddings.json` (all-MiniLM-L6-v2, 384-d). UMAP is not
//! bit-reproducible across implementations, so the tests check structure. The Rust
//! figures are from `tests/parity.rs`; the ARI is from the Python check described below.
//!
//! - **15-nearest-neighbour overlap** with umap-learn's output (Euclidean, mean fraction
//!   shared): **0.835** (test floor 0.80). For reference, the 15-NN overlap of each
//!   output with the input cosine neighbourhoods is 0.541 for Rust and 0.556 for
//!   umap-learn.
//! - **Trustworthiness** (k = 15, cosine in the input, Euclidean in the output): Rust
//!   **0.904**; umap-learn **0.912**; PCA(5) **0.833** (test floor 0.89). The score is
//!   checked against sklearn's `trustworthiness` on umap-learn's output (agreement to
//!   1e-4) before it is used on the Rust output.
//! - **HDBSCAN ARI** against BERTopic's topics, with Python `hdbscan`
//!   (`min_cluster_size = 10`) on each output: Rust seeds 1 to 5 give 0.57, 0.34, 0.63,
//!   0.28, 0.34 (mean 0.43; seed 42, the default, gives 0.61). umap-learn's own output
//!   gives 1.00 (seed 42, the reference), and over seeds 1 to 5 gives 0.65, 0.61, 0.58,
//!   0.62, 0.51 (mean 0.59). So the Rust output clusters less like BERTopic's, and more
//!   variably across seeds. Reproduce with `pyref/bertopic-reduce.py --hdbscan-check`
//!   on the file written by the ignored test `write_umap_output_for_hdbscan_check`.
//! - **Determinism**: two fits with the same seed give bit-identical embeddings and
//!   transforms (tested); a different seed changes the output (tested). Independence of
//!   the rayon thread count is claimed by rune-umap and is not tested here.
//! - **Transform**: 100 held-out vocabulary embeddings, transformed after fitting on the
//!   240 documents. Their 15 nearest fitted points, against their 15 nearest documents in
//!   the input: Rust **0.399**, umap-learn **0.449**, chance 0.063 (test floor 0.37).
//!   Training documents transformed by `transform` land nearest their own fitted point
//!   for **0.488** of them (Rust) and **1.000** (umap-learn); test floor 0.45.
//! - **Run time** on the 240 documents: a UMAP fit takes about 90 to 100 ms, and PCA(5)
//!   about 130 to 170 ms (both in release and in the test profile; the timing test is
//!   `fit_time_on_240_documents`, ignored by default).
//!
//! PCA matches scikit-learn's `PCA(n_components=5, svd_solver="full")` on the same data:
//! components (same signs, `svd_flip` convention) within 1e-4, mean and explained variance
//! within 1e-6 relative, and the transforms of the documents and of the held-out words
//! identical at the workspace's f32 precision.
//!
//! # Gaps against umap-learn
//!
//! - **`transform` placement.** rune-umap initialises each new point from its
//!   neighbours with weights `1 / distance`, where umap-learn uses fuzzy memberships.
//!   A training point's own zero-distance neighbour then takes all the weight, so
//!   umap-learn returns training points to their fitted positions and this does not.
//!   That is the 0.488 against 1.000 above, and it lowers the held-out overlap a little.
//!   Closing it needs umap-learn's `init_transform` ported against the fitted graph.
//!   rune-umap keeps its training points and graph private, so `Umap` would have to
//!   keep its own copy of the training matrix.
//! - **Cluster structure.** HDBSCAN on the output agrees less with BERTopic's topics than
//!   on umap-learn's output, and varies more across seeds (above). The cause is not
//!   isolated; likely candidates are the spectral initialisation and the optimiser's
//!   convergence, not the neighbour graph (the 15-NN overlap is 0.835).
//! - **Not exposed**: `init` (rune-umap's spectral or random only, spectral by default),
//!   `spread`, `n_epochs`, `negative_sample_rate` and `learning_rate` (all at
//!   umap-learn's defaults: spread 1.0, 500 epochs for up to 10,000 rows, 5 negative
//!   samples, learning rate 1.0), supervised and densMAP modes. The metric is fixed to
//!   cosine. The seed is required, so there is no unseeded fit.
//! - **Neighbour search.** rune-umap uses exact search up to 4,096 rows and NN-descent
//!   above that. umap-learn uses pynndescent, which is approximate.
//! - **Precision.** Computed in f64 and returned as the workspace's f32 `Matrix`.
//!
//! PCA has no `svd_solver` or whitening options. It eigendecomposes the d x d covariance
//! matrix in O(d³) time, which is fine for embedding widths (384 to 1,024) but not for
//! very wide inputs.

mod identity;
mod pca;
mod umap;

pub use identity::Identity;
pub use pca::Pca;
pub use umap::Umap;
