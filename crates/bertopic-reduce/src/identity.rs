//! The identity reducer: BERTopic's `BaseDimensionalityReduction`, which skips
//! reduction and clusters the embeddings as they are.

use bertopic_core::{Matrix, Reducer, Result};

/// Returns its input unchanged, in both `fit_transform` and `transform`.
///
/// Use it to run BERTopic without dimensionality reduction (`umap_model=BaseDimensionalityReduction()`
/// in Python). HDBSCAN then clusters the full-width embeddings.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Identity;

impl Reducer for Identity {
    fn fit_transform(&mut self, x: &Matrix) -> Result<Matrix> {
        Ok(x.clone())
    }

    fn transform(&self, x: &Matrix) -> Result<Matrix> {
        Ok(x.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn returns_its_input() {
        let x = Matrix::from_rows(&[vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]]).unwrap();
        let mut r = Identity;
        assert_eq!(r.fit_transform(&x).unwrap(), x);
        assert_eq!(r.transform(&x).unwrap(), x);
    }
}
