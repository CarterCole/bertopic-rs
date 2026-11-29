//! Clustering, implementing `bertopic_core::Clusterer`.
//!
//! - HDBSCAN through an existing crate (hdbscan or petal-clustering) with BERTopic's
//!   defaults: `min_cluster_size = 10`, euclidean metric, excess-of-mass selection,
//!   membership probabilities, and an approximate predict for new points.
//! - k-means, and fixed labels (for tests).
