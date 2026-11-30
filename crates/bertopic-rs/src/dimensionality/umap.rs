//! UMAP, implementing `crate::Reducer`, with BERTopic's defaults.
//!
//! The optimisation is rune-umap's (see the crate docs for why that crate was chosen).
//! Its `transform` initialises each new point at its training neighbours' weighted
//! centroid and then optimises only the new points, as umap-learn does.

use crate::dimensionality::transform::{self, Model};
use crate::{Error, Matrix, Reducer, Result};
use super::rune_umap::{FittedUmap, Metric, Umap as RuneUmap, UmapError};

/// UMAP to `n_components` dimensions, with BERTopic's defaults.
///
/// Defaults: `n_neighbors = 15`, `n_components = 5`, `min_dist = 0.0`, and the cosine
/// metric (fixed here, as BERTopic uses it for embeddings). The seed is required, so a
/// fit is repeatable: the same seed and input give the same embedding.
#[derive(Clone, Debug)]
pub struct Umap {
    n_neighbors: usize,
    n_components: usize,
    min_dist: f64,
    seed: u64,
    /// The training points, kept for `transform` (umap-learn's transform needs them).
    train: Option<Matrix>,
    fitted: Option<FittedUmap>,
}

impl Umap {
    /// UMAP with BERTopic's defaults and this seed.
    pub fn new(seed: u64) -> Umap {
        Umap {
            n_neighbors: 15,
            n_components: 5,
            min_dist: 0.0,
            seed,
            train: None,
            fitted: None,
        }
    }

    /// Size of each point's neighbourhood (`n_neighbors`, default 15).
    pub fn n_neighbors(mut self, k: usize) -> Umap {
        self.n_neighbors = k;
        self
    }

    /// Output dimensions (`n_components`, default 5).
    pub fn n_components(mut self, d: usize) -> Umap {
        self.n_components = d;
        self
    }

    /// Minimum distance between output points (`min_dist`, default 0.0).
    pub fn min_dist(mut self, d: f64) -> Umap {
        self.min_dist = d;
        self
    }

    /// The fitted model, or `None` before `fit_transform`.
    pub fn fitted(&self) -> Option<&FittedUmap> {
        self.fitted.as_ref()
    }

    fn configured(&self) -> RuneUmap {
        RuneUmap::new()
            .n_neighbors(self.n_neighbors)
            .n_components(self.n_components)
            .min_dist(self.min_dist)
            .metric(Metric::Cosine)
            .random_seed(self.seed)
    }
}

fn to_rows(x: &Matrix) -> Vec<Vec<f64>> {
    x.iter_rows()
        .map(|r| r.iter().map(|&v| f64::from(v)).collect())
        .collect()
}

fn to_matrix(rows: &[Vec<f64>], cols: usize) -> Result<Matrix> {
    let data: Vec<f32> = rows.iter().flatten().map(|&v| v as f32).collect();
    Matrix::new(rows.len(), cols, data)
}

fn umap_error(e: UmapError) -> Error {
    match e {
        UmapError::Empty | UmapError::NoFeatures | UmapError::DimensionMismatch { .. } => {
            Error::Shape(e.to_string())
        }
        UmapError::InvalidParameter { .. } | UmapError::TooFewSamples { .. } => {
            Error::Param(e.to_string())
        }
        _ => Error::Other(e.to_string()),
    }
}

impl Reducer for Umap {
    fn fit_transform(&mut self, x: &Matrix) -> Result<Matrix> {
        let fitted = self.configured().try_fit(&to_rows(x)).map_err(umap_error)?;
        let out = to_matrix(&fitted.embedding, self.n_components)?;
        self.train = Some(x.clone());
        self.fitted = Some(fitted);
        Ok(out)
    }

    fn transform(&self, x: &Matrix) -> Result<Matrix> {
        let fitted = self.fitted.as_ref().ok_or(Error::NotFitted("Umap"))?;
        let train = self.train.as_ref().ok_or(Error::NotFitted("Umap"))?;
        let (a, b) = fitted.ab();
        let model = Model {
            train,
            embedding: &fitted.embedding,
            a,
            b,
            n_neighbors: self.n_neighbors,
            learning_rate: 1.0,
            negative_sample_rate: 5,
            seed: self.seed,
        };
        transform::transform(&model, x)
    }
}
