//! Dimensionality reduction, implementing `bertopic_core::Reducer`.
//!
//! - UMAP through an existing crate (umap-rs or similar) with BERTopic's defaults:
//!   `n_neighbors = 15`, `n_components = 5`, `min_dist = 0.0`, cosine metric, a seed
//!   for reproducibility, and `transform` for new points.
//! - PCA, and the identity (BERTopic's BaseDimensionalityReduction).
