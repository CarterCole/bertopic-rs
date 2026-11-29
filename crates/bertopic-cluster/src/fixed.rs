//! Fixed labels, for tests and for replaying a known assignment.

use bertopic_core::{Clusterer, Error, Matrix, Prediction, Result, Topic};

/// A clusterer that returns the labels it was given. It is for tests, and for replaying
/// an assignment from elsewhere. Its labels apply to the rows it was built for, so
/// `predict` needs a matrix with the same number of rows.
#[derive(Clone, Debug, PartialEq)]
pub struct Fixed {
    labels: Vec<Topic>,
}

impl Fixed {
    /// A clusterer whose assignment is `labels`, one per document.
    pub fn new(labels: Vec<Topic>) -> Self {
        Fixed { labels }
    }

    /// The labels this clusterer returns.
    pub fn labels(&self) -> &[Topic] {
        &self.labels
    }
}

impl Clusterer for Fixed {
    fn fit_predict(&mut self, x: &Matrix) -> Result<Prediction> {
        self.predict(x)
    }

    fn predict(&self, x: &Matrix) -> Result<Prediction> {
        if x.rows() != self.labels.len() {
            return Err(Error::Shape(format!(
                "{} rows for {} fixed labels",
                x.rows(),
                self.labels.len()
            )));
        }
        Ok(Prediction {
            topics: self.labels.clone(),
            probabilities: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn returns_its_labels() {
        let x = Matrix::zeros(3, 2);
        let mut f = Fixed::new(vec![0, -1, 1]);
        assert_eq!(f.fit_predict(&x).unwrap().topics, vec![0, -1, 1]);
        assert!(f.predict(&Matrix::zeros(2, 2)).is_err());
    }
}
