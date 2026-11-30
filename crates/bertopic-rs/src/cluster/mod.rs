//! Clustering, implementing [`Clusterer`](crate::Clusterer): BERTopic's `bertopic.cluster`.
//!
//! - `Hdbscan` (feature `hdbscan`): HDBSCAN with BERTopic's defaults (`min_cluster_size = 10`, euclidean,
//!   excess-of-mass selection), membership probabilities and `approximate_predict`,
//!   matching the `hdbscan` package (0.8.44) that BERTopic uses.
//! - [`KMeans`]: k-means with k-means++ seeding and nearest-centroid `predict`.
//! - [`Fixed`]: given labels, for tests.
//!
//! # Choice of HDBSCAN crate
//!
//! No Rust crate gives all of hdbscan's outputs. Surveyed on `reduced` (240 points, 5
//! dimensions), against hdbscan 0.8.44:
//!
//! - `hdbscan` 0.12 gives labels only: no condensed tree, probabilities or prediction.
//! - `anofox-ml-cluster` gives labels and probabilities, but not its tree, and no
//!   prediction. It pulls in a large dependency tree (faer, rayon, and other anofox crates).
//! - `petal-clustering` gives labels and outlier scores, but no probabilities or prediction.
//! - `rune-hdbscan` is O(n²), with no prediction and no choice of selection method.
//! - `hdbscan-rs` 0.6.1 exposes its core distances, minimum spanning tree and k-d tree.
//!   Its core distances and MST weights match hdbscan's to about 1e-10. Its condensed tree
//!   assigns the points that fall out of a split a different lambda (78 of 240 points
//!   differ), and its probabilities and prediction are different formulas.
//!
//! So `Hdbscan` takes the exact Euclidean parts from `hdbscan-rs`: core distances, the
//! mutual-reachability MST and the k-d tree that prediction searches. Everything after the
//! MST is ported from hdbscan 0.8.44's `hdbscan/_hdbscan_linkage.pyx`,
//! `_hdbscan_tree.pyx`, `hdbscan_.py` and `prediction.py`: the single-linkage tree, the
//! condensed tree, excess-of-mass and leaf selection, labels, membership probabilities,
//! and `approximate_predict`.
//!
//! # Parity with hdbscan
//!
//! `tests/cluster_parity.rs` checks the ported steps against `pyref/bertopic-cluster.py`'s output,
//! and the whole pipeline against the shared fixtures:
//!
//! - Given hdbscan's own single-linkage tree (`fixtures/bertopic-cluster/full.json`), the
//!   condensed tree matches row for row, the labels are the same partition, and the
//!   probabilities match to 1e-12.
//! - Given the same tree, `approximate_predict` on 40 held-out points matches
//!   `hdbscan.approximate_predict`: the same partition, and probabilities to 1e-9.
//! - From the points on `reduced`, with the MST from `hdbscan-rs`: 6 clusters and 74
//!   noise points, as in hdbscan. ARI against `hdbscan_labels` is 0.9968, and 31 of 240
//!   labels differ. Held-out prediction (fit on 200 points) agrees with hdbscan on 38 of
//!   40 labels, ARI 1.0.
//!
//! The remaining differences come from equal-weight MST edges. `hdbscan-rs` and hdbscan
//! have the same MST weights, but 202 mutual-reachability values are tied, so the two can
//! take tied edges in a different order and then build a different dendrogram. hdbscan
//! shows the same effect itself: its `generic` (scipy) and Boruvka MSTs differ in 33 of
//! these labels, and their probabilities differ by up to 0.11 on the points whose labels
//! agree. Our whole-pipeline probabilities differ by up to 0.26 on those points. Matching
//! hdbscan's order would need its Boruvka implementation, so we do not try.
//!
//! Not implemented: `allow_single_cluster`, `cluster_selection_epsilon`,
//! `max_cluster_size`, outlier scores, and metrics other than euclidean. BERTopic does
//! not use them.
//!
//! # Example
//!
//! ```
//! # #[cfg(feature = "hdbscan")] {
//! use bertopic::cluster::Hdbscan;
//! use bertopic::{Clusterer, Matrix};
//!
//! // Two tight groups of 12 points, far apart.
//! let mut rows = Vec::new();
//! for i in 0..12 {
//!     let j = i as f32 * 0.01;
//!     rows.push(vec![j, j]);
//!     rows.push(vec![5.0 + j, 5.0 - j]);
//! }
//! let x = Matrix::from_rows(&rows).unwrap();
//! let mut hdbscan = Hdbscan::default();
//! let prediction = hdbscan.fit_predict(&x).unwrap();
//! assert_eq!(prediction.topics.iter().filter(|&&t| t == 0).count(), 12);
//! assert_eq!(prediction.topics.iter().filter(|&&t| t == 1).count(), 12);
//! # }
//! ```

#[cfg(feature = "hdbscan")]
mod condensed;
mod fixed;
#[cfg(feature = "hdbscan")]
mod hdbscan;
mod kmeans;
#[cfg(feature = "hdbscan")]
mod linkage;

#[cfg(feature = "hdbscan")]
pub use condensed::{Clustering, CondensedRow, Selection};
pub use fixed::Fixed;
#[cfg(feature = "hdbscan")]
pub use hdbscan::Hdbscan;
pub use kmeans::KMeans;
#[cfg(feature = "hdbscan")]
pub use linkage::{Merge, single_linkage};
