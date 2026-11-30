//! An embedder that looks documents up in a table of vectors.

use std::collections::HashMap;

use bertopic_core::{Embedder, Error, Matrix, Result};

/// Returns the vector stored for each text. Use it in tests, or when the vectors were
/// computed elsewhere (another process, another model) and are only passed in.
///
/// `embed` fails for a text that is not in the table, rather than guessing a vector.
#[derive(Clone, Debug)]
pub struct Precomputed {
    dim: usize,
    vectors: HashMap<String, Vec<f32>>,
}

impl Precomputed {
    /// Pair each text with its row of `vectors`. The same text may appear twice only
    /// with the same vector; two different vectors for one text are an error.
    pub fn new(texts: &[&str], vectors: &Matrix) -> Result<Self> {
        if texts.len() != vectors.rows() {
            return Err(Error::Shape(format!("{} texts for {} vectors", texts.len(), vectors.rows())));
        }
        let mut table: HashMap<String, Vec<f32>> = HashMap::with_capacity(texts.len());
        for (text, row) in texts.iter().zip(vectors.iter_rows()) {
            match table.get(*text) {
                Some(existing) if existing.as_slice() != row => {
                    return Err(Error::Param(format!("two different vectors for {text:?}")));
                }
                Some(_) => {}
                None => {
                    table.insert((*text).to_string(), row.to_vec());
                }
            }
        }
        Ok(Self { dim: vectors.cols(), vectors: table })
    }

    /// Number of distinct texts in the table.
    pub fn len(&self) -> usize {
        self.vectors.len()
    }

    /// Whether the table holds no texts.
    pub fn is_empty(&self) -> bool {
        self.vectors.is_empty()
    }
}

impl Embedder for Precomputed {
    fn embed(&self, docs: &[&str]) -> Result<Matrix> {
        let mut data = Vec::with_capacity(docs.len() * self.dim);
        for doc in docs {
            let row = self
                .vectors
                .get(*doc)
                .ok_or_else(|| Error::Other(format!("no precomputed vector for {doc:?}")))?;
            data.extend_from_slice(row);
        }
        Matrix::new(docs.len(), self.dim, data)
    }

    fn dim(&self) -> usize {
        self.dim
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn looks_up_vectors_and_rejects_unknown_text() {
        let vectors = Matrix::from_rows(&[vec![1.0, 0.0], vec![0.0, 1.0]]).unwrap();
        let e = Precomputed::new(&["a", "b"], &vectors).unwrap();
        assert_eq!((e.len(), e.dim()), (2, 2));
        let m = e.embed(&["b", "a", "b"]).unwrap();
        assert_eq!(m.data(), &[0.0, 1.0, 1.0, 0.0, 0.0, 1.0]);
        assert!(e.embed(&["c"]).is_err());
        assert_eq!(e.embed(&[]).unwrap().rows(), 0);
    }

    #[test]
    fn repeated_text_must_have_the_same_vector() {
        let same = Matrix::from_rows(&[vec![1.0], vec![1.0]]).unwrap();
        assert_eq!(Precomputed::new(&["a", "a"], &same).unwrap().len(), 1);
        let differ = Matrix::from_rows(&[vec![1.0], vec![2.0]]).unwrap();
        assert!(Precomputed::new(&["a", "a"], &differ).is_err());
        assert!(Precomputed::new(&["a"], &differ).is_err());
    }
}
