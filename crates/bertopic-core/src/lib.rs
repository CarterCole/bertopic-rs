//! Shared types and the stage traits every bertopic-rs crate builds against.
//!
//! BERTopic is a pipeline of swappable stages: embed documents, reduce the
//! embeddings, cluster them, count each cluster's words, weight those counts with
//! class-based TF-IDF, and refine each topic's words with representation models.
//! Each stage is a trait here; each crate in the workspace implements one stage, and
//! the `bertopic` crate wires them together.
//!
//! Keep this crate small and stable. The other crates are written in parallel
//! against it, so a change here goes through the coordinator (see PLAN.md).

use std::collections::BTreeMap;
use std::path::PathBuf;

use serde::{Deserialize, Serialize, de::DeserializeOwned};

pub mod rng;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("shape mismatch: {0}")]
    Shape(String),
    #[error("{0} is not fitted")]
    NotFitted(&'static str),
    #[error("invalid parameter: {0}")]
    Param(String),
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    #[error("{0}")]
    Other(String),
}

pub type Result<T> = std::result::Result<T, Error>;

/// A topic id. `-1` is the outlier topic, as in BERTopic.
pub type Topic = i64;
pub const OUTLIER: Topic = -1;

/// A dense row-major matrix of f32: one row per document (or topic, or word).
/// Serialised as `{"rows": r, "cols": c, "data": [row-major values]}`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Matrix {
    rows: usize,
    cols: usize,
    data: Vec<f32>,
}

impl Matrix {
    pub fn new(rows: usize, cols: usize, data: Vec<f32>) -> Result<Matrix> {
        if data.len() != rows * cols {
            return Err(Error::Shape(format!("{} values for a {rows}x{cols} matrix", data.len())));
        }
        Ok(Matrix { rows, cols, data })
    }

    pub fn zeros(rows: usize, cols: usize) -> Matrix {
        Matrix { rows, cols, data: vec![0.0; rows * cols] }
    }

    /// From equal-length rows; an empty slice gives a 0x0 matrix.
    pub fn from_rows(rows: &[Vec<f32>]) -> Result<Matrix> {
        let cols = rows.first().map_or(0, Vec::len);
        if let Some(r) = rows.iter().find(|r| r.len() != cols) {
            return Err(Error::Shape(format!("row of length {} among rows of length {cols}", r.len())));
        }
        Ok(Matrix { rows: rows.len(), cols, data: rows.concat() })
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    pub fn row(&self, i: usize) -> &[f32] {
        &self.data[i * self.cols..(i + 1) * self.cols]
    }

    pub fn row_mut(&mut self, i: usize) -> &mut [f32] {
        &mut self.data[i * self.cols..(i + 1) * self.cols]
    }

    pub fn iter_rows(&self) -> impl Iterator<Item = &[f32]> {
        (0..self.rows).map(|i| self.row(i))
    }

    pub fn data(&self) -> &[f32] {
        &self.data
    }

    pub fn into_data(self) -> Vec<f32> {
        self.data
    }

    /// The given rows, in the given order.
    pub fn select_rows(&self, idx: &[usize]) -> Matrix {
        let mut data = Vec::with_capacity(idx.len() * self.cols);
        for &i in idx {
            data.extend_from_slice(self.row(i));
        }
        Matrix { rows: idx.len(), cols: self.cols, data }
    }

    /// Scale every row to unit L2 length (zero rows stay zero).
    pub fn normalize_rows(&mut self) {
        for i in 0..self.rows {
            let r = self.row_mut(i);
            let n = r.iter().map(|v| v * v).sum::<f32>().sqrt();
            if n > 0.0 {
                r.iter_mut().for_each(|v| *v /= n);
            }
        }
    }
}

/// A sparse matrix in compressed sparse row form, with scipy's field names:
/// row i's entries are `indices[indptr[i]..indptr[i + 1]]` with those `values`.
/// Column indices within a row are strictly increasing.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Csr {
    rows: usize,
    cols: usize,
    indptr: Vec<usize>,
    indices: Vec<usize>,
    values: Vec<f64>,
}

impl Csr {
    pub fn new(rows: usize, cols: usize, indptr: Vec<usize>, indices: Vec<usize>, values: Vec<f64>) -> Result<Csr> {
        if indptr.len() != rows + 1 || indptr[0] != 0 || indptr[rows] != indices.len() {
            return Err(Error::Shape(format!("indptr of length {} for {rows} rows and {} entries", indptr.len(), indices.len())));
        }
        if indices.len() != values.len() {
            return Err(Error::Shape(format!("{} indices but {} values", indices.len(), values.len())));
        }
        for i in 0..rows {
            let (a, b) = (indptr[i], indptr[i + 1]);
            if a > b {
                return Err(Error::Shape(format!("indptr decreases at row {i}")));
            }
            let row = &indices[a..b];
            if row.iter().any(|&c| c >= cols) || row.windows(2).any(|w| w[0] >= w[1]) {
                return Err(Error::Shape(format!("row {i}: columns out of range or not strictly increasing")));
            }
        }
        Ok(Csr { rows, cols, indptr, indices, values })
    }

    /// A matrix with no entries.
    pub fn empty(rows: usize, cols: usize) -> Csr {
        Csr { rows, cols, indptr: vec![0; rows + 1], indices: vec![], values: vec![] }
    }

    /// From dense rows, keeping the non-zero values.
    pub fn from_dense(rows: &[Vec<f64>], cols: usize) -> Result<Csr> {
        let (mut indptr, mut indices, mut values) = (vec![0], vec![], vec![]);
        for r in rows {
            if r.len() != cols {
                return Err(Error::Shape(format!("dense row of length {} for {cols} columns", r.len())));
            }
            for (j, &v) in r.iter().enumerate().filter(|(_, v)| **v != 0.0) {
                indices.push(j);
                values.push(v);
            }
            indptr.push(indices.len());
        }
        Ok(Csr { rows: rows.len(), cols, indptr, indices, values })
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    /// Row i's column indices and values.
    pub fn row(&self, i: usize) -> (&[usize], &[f64]) {
        let (a, b) = (self.indptr[i], self.indptr[i + 1]);
        (&self.indices[a..b], &self.values[a..b])
    }

    pub fn get(&self, i: usize, j: usize) -> f64 {
        let (idx, val) = self.row(i);
        idx.binary_search(&j).map_or(0.0, |k| val[k])
    }

    pub fn to_dense(&self) -> Vec<Vec<f64>> {
        (0..self.rows)
            .map(|i| {
                let mut r = vec![0.0; self.cols];
                let (idx, val) = self.row(i);
                idx.iter().zip(val).for_each(|(&j, &v)| r[j] = v);
                r
            })
            .collect()
    }

    pub fn indptr(&self) -> &[usize] {
        &self.indptr
    }

    pub fn indices(&self) -> &[usize] {
        &self.indices
    }

    pub fn values(&self) -> &[f64] {
        &self.values
    }
}

/// Cluster assignments, with the clusterer's membership strength for each when it
/// has one (HDBSCAN's `probabilities_`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Prediction {
    pub topics: Vec<Topic>,
    pub probabilities: Option<Vec<f32>>,
}

/// Documents to vectors. BERTopic's default is sentence-transformers'
/// all-MiniLM-L6-v2.
pub trait Embedder {
    fn embed(&self, docs: &[&str]) -> Result<Matrix>;
    /// Width of the vectors `embed` returns.
    fn dim(&self) -> usize;
}

/// Dimensionality reduction (UMAP by default).
pub trait Reducer {
    fn fit_transform(&mut self, x: &Matrix) -> Result<Matrix>;
    /// Place new points in the fitted space.
    fn transform(&self, x: &Matrix) -> Result<Matrix>;
}

/// Clustering (HDBSCAN by default). Outliers get `OUTLIER`.
pub trait Clusterer {
    fn fit_predict(&mut self, x: &Matrix) -> Result<Prediction>;
    /// Assign new points to the fitted clusters (HDBSCAN's `approximate_predict`).
    fn predict(&self, x: &Matrix) -> Result<Prediction>;
}

/// Documents to term counts (scikit-learn's CountVectorizer by default).
pub trait Vectorizer {
    /// Learn the vocabulary from `docs` and return their counts (docs x vocabulary).
    fn fit_transform(&mut self, docs: &[&str]) -> Result<Csr>;
    /// Counts of `docs` over the fitted vocabulary.
    fn transform(&self, docs: &[&str]) -> Result<Csr>;
    /// The fitted vocabulary in column order.
    fn vocabulary(&self) -> &[String];
}

/// Term counts per topic to term weights per topic (class-based TF-IDF).
pub trait Weighting {
    /// Fit on per-topic counts (topics x vocabulary) and return their weights.
    fn fit_transform(&mut self, counts: &Csr) -> Result<Csr>;
    fn transform(&self, counts: &Csr) -> Result<Csr>;
}

/// Each topic's words with their scores, best first.
pub type TopicWords = BTreeMap<Topic, Vec<(String, f32)>>;

/// What a representation model may draw on once the topics are fitted.
pub struct TopicContext<'a> {
    pub docs: &'a [&'a str],
    /// Topic of each document.
    pub doc_topics: &'a [Topic],
    /// The topic of each row of `c_tf_idf`, ascending (so the outlier topic first).
    pub topic_ids: &'a [Topic],
    /// Weighted terms per topic (topics x vocabulary).
    pub c_tf_idf: &'a Csr,
    pub vocabulary: &'a [String],
    /// Each document's weighted terms (documents x vocabulary), from the same
    /// vectorizer and weighting as `c_tf_idf`, as BERTopic's
    /// `ctfidf_model.transform(vectorizer_model.transform(docs))`. A representation
    /// that needs them may rebuild them when this is `None`.
    pub doc_weights: Option<&'a Csr>,
    pub embedder: Option<&'a dyn Embedder>,
    pub doc_embeddings: Option<&'a Matrix>,
}

/// Refines topic words (KeyBERTInspired, MaximalMarginalRelevance, ...). Gets the
/// current words (from c-TF-IDF or an earlier model in a chain) and returns new ones.
pub trait Representation {
    fn extract(&self, ctx: &TopicContext<'_>, current: &TopicWords) -> Result<TopicWords>;
}

/// The workspace's fixtures/ folder, where the Python reference outputs live.
pub fn fixtures_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures")
}

/// Read a JSON fixture by its path under fixtures/.
pub fn load_fixture<T: DeserializeOwned>(rel: &str) -> Result<T> {
    let path = fixtures_dir().join(rel);
    let text = std::fs::read_to_string(&path).map_err(|e| Error::Other(format!("{}: {e}", path.display())))?;
    Ok(serde_json::from_str(&text)?)
}

/// A matrix as the fixtures store it: inline `data`, or `f32_file` naming a file of
/// little-endian f32 beside the JSON (used for large embedding matrices).
#[derive(Deserialize)]
struct MatrixFixture {
    rows: usize,
    cols: usize,
    data: Option<Vec<f32>>,
    f32_file: Option<String>,
}

/// Read a matrix from a fixture JSON value, given the folder its `f32_file` is in.
pub fn matrix_from_fixture(value: &serde_json::Value, dir: &std::path::Path) -> Result<Matrix> {
    let m: MatrixFixture = serde_json::from_value(value.clone())?;
    let data = match (m.data, m.f32_file) {
        (Some(d), _) => d,
        (None, Some(f)) => {
            let bytes = std::fs::read(dir.join(&f)).map_err(|e| Error::Other(format!("{f}: {e}")))?;
            if bytes.len() % 4 != 0 {
                return Err(Error::Shape(format!("{f}: {} bytes is not a whole number of f32", bytes.len())));
            }
            bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
        }
        (None, None) => return Err(Error::Other("matrix fixture has neither data nor f32_file".into())),
    };
    Matrix::new(m.rows, m.cols, data)
}

/// Read the matrix at `field` of the JSON fixture `rel` under fixtures/.
pub fn load_matrix_fixture(rel: &str, field: &str) -> Result<Matrix> {
    let path = fixtures_dir().join(rel);
    let value: serde_json::Value = load_fixture(rel)?;
    let m = value.get(field).ok_or_else(|| Error::Other(format!("{rel} has no field {field}")))?;
    matrix_from_fixture(m, path.parent().unwrap_or(&fixtures_dir()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matrix_rows_and_selection() {
        let m = Matrix::from_rows(&[vec![3.0, 4.0], vec![0.0, 0.0], vec![1.0, 0.0]]).unwrap();
        assert_eq!((m.rows(), m.cols()), (3, 2));
        assert_eq!(m.select_rows(&[2, 0]).data(), &[1.0, 0.0, 3.0, 4.0]);
        let mut n = m.clone();
        n.normalize_rows();
        assert_eq!(n.row(0), &[0.6, 0.8]);
        assert_eq!(n.row(1), &[0.0, 0.0]);
        assert!(Matrix::new(2, 2, vec![1.0]).is_err());
        assert!(Matrix::from_rows(&[vec![1.0], vec![1.0, 2.0]]).is_err());
    }

    #[test]
    fn csr_round_trip_and_checks() {
        let dense = vec![vec![0.0, 2.0, 0.0], vec![0.0, 0.0, 0.0], vec![1.0, 0.0, 3.0]];
        let c = Csr::from_dense(&dense, 3).unwrap();
        assert_eq!(c.nnz(), 3);
        assert_eq!(c.to_dense(), dense);
        assert_eq!(c.get(2, 2), 3.0);
        assert_eq!(c.get(1, 0), 0.0);
        assert!(Csr::new(1, 2, vec![0, 2], vec![1, 0], vec![1.0, 1.0]).is_err());
        assert!(Csr::new(1, 2, vec![0, 1], vec![2], vec![1.0]).is_err());
        let json = serde_json::to_string(&c).unwrap();
        assert_eq!(serde_json::from_str::<Csr>(&json).unwrap(), c);
    }

    #[test]
    fn fixtures_dir_is_the_workspace_folder() {
        assert!(fixtures_dir().join("corpus/meanings.txt").exists());
    }

    #[test]
    fn shared_fixtures_load() {
        let docs = load_matrix_fixture("shared/embeddings.json", "embeddings").unwrap();
        assert_eq!((docs.rows(), docs.cols()), (240, 384));
        let words = load_matrix_fixture("shared/vocab_embeddings.json", "embeddings").unwrap();
        assert_eq!(words.cols(), 384);
        let reduced = load_matrix_fixture("shared/pipeline.json", "reduced").unwrap();
        assert_eq!((reduced.rows(), reduced.cols()), (240, 5));
        let p: serde_json::Value = load_fixture("shared/pipeline.json").unwrap();
        let c: Csr = serde_json::from_value(p["c_tf_idf"].clone()).unwrap();
        assert_eq!(c.rows(), p["topic_ids"].as_array().unwrap().len());
    }
}
