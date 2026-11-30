//! The data types every stage shares: dense and sparse matrices, topic ids, cluster
//! predictions, and the crate's error type.

use serde::{Deserialize, Serialize};

/// What every stage and the model return on failure.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// Inputs whose sizes do not fit together.
    #[error("shape mismatch: {0}")]
    Shape(String),
    /// A method that needs a fitted model or stage, called before `fit`.
    #[error("{0} is not fitted")]
    NotFitted(&'static str),
    /// A parameter or option outside what the stage accepts.
    #[error("invalid parameter: {0}")]
    Param(String),
    /// Reading a model or a file failed.
    #[error(transparent)]
    Io(#[from] std::io::Error),
    /// Parsing JSON (a model's configuration, a fixture) failed.
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    /// Anything else, described in the message.
    #[error("{0}")]
    Other(String),
}

/// The crate's result type.
pub type Result<T> = std::result::Result<T, Error>;

/// A topic id. `-1` is the outlier topic, as in BERTopic.
pub type Topic = i64;
/// The outlier topic, `-1`: documents the clusterer left unassigned.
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
    /// From row-major `data`; errors unless it holds `rows * cols` values.
    pub fn new(rows: usize, cols: usize, data: Vec<f32>) -> Result<Matrix> {
        if data.len() != rows * cols {
            return Err(Error::Shape(format!("{} values for a {rows}x{cols} matrix", data.len())));
        }
        Ok(Matrix { rows, cols, data })
    }

    /// A `rows` by `cols` matrix of zeros.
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

    /// The number of rows.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// The number of columns.
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Row `i`. Panics if `i` is out of range.
    pub fn row(&self, i: usize) -> &[f32] {
        &self.data[i * self.cols..(i + 1) * self.cols]
    }

    /// Row `i`, to change in place. Panics if `i` is out of range.
    pub fn row_mut(&mut self, i: usize) -> &mut [f32] {
        &mut self.data[i * self.cols..(i + 1) * self.cols]
    }

    /// The rows in order.
    pub fn iter_rows(&self) -> impl Iterator<Item = &[f32]> {
        (0..self.rows).map(|i| self.row(i))
    }

    /// All values, row-major.
    pub fn data(&self) -> &[f32] {
        &self.data
    }

    /// All values, row-major, without copying.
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
    /// From scipy's three arrays; errors unless they describe a valid matrix with
    /// strictly increasing columns within each row.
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

    /// The number of rows.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// The number of columns.
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// The number of stored entries.
    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    /// Row i's column indices and values.
    pub fn row(&self, i: usize) -> (&[usize], &[f64]) {
        let (a, b) = (self.indptr[i], self.indptr[i + 1]);
        (&self.indices[a..b], &self.values[a..b])
    }

    /// The value at row `i`, column `j` (0 where nothing is stored).
    pub fn get(&self, i: usize, j: usize) -> f64 {
        let (idx, val) = self.row(i);
        idx.binary_search(&j).map_or(0.0, |k| val[k])
    }

    /// The dense rows.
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

    /// Where each row's entries start in `indices` and `values`, then the entry count.
    pub fn indptr(&self) -> &[usize] {
        &self.indptr
    }

    /// The column of each stored entry.
    pub fn indices(&self) -> &[usize] {
        &self.indices
    }

    /// The value of each stored entry.
    pub fn values(&self) -> &[f64] {
        &self.values
    }
}

/// Cluster assignments, with the clusterer's membership strength for each when it
/// has one (HDBSCAN's `probabilities_`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Prediction {
    /// The cluster of each point, [`OUTLIER`] for noise.
    pub topics: Vec<Topic>,
    /// Each point's membership strength in its cluster, when the clusterer has one.
    pub probabilities: Option<Vec<f32>>,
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
}
