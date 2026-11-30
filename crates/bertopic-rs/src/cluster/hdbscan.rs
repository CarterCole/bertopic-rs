//! HDBSCAN with the `hdbscan` package's outputs: labels, membership probabilities and
//! `approximate_predict`, with BERTopic's defaults.

use crate::{Clusterer, Error, Matrix, Prediction, Result, Topic};
use hdbscan_rs::Metric;
use hdbscan_rs::core_distance::{compute_core_distances, compute_core_distances_with_nn};
use hdbscan_rs::kdtree_bounded::BoundedKdTree;
use hdbscan_rs::mst::auto_mst;
use ndarray::Array2;

use crate::cluster::condensed::{Clustering, CondensedRow, Selection, cluster, condense, select};
use crate::cluster::linkage::{Merge, single_linkage};

/// HDBSCAN as BERTopic runs it: `HDBSCAN(min_cluster_size=10, metric="euclidean",
/// cluster_selection_method="eom", prediction_data=True)`.
///
/// `fit_predict` gives the labels (`-1` for outliers) and the membership probabilities
/// (hdbscan's `probabilities_`). `predict` assigns new points to the fitted clusters the
/// way hdbscan's `approximate_predict` does.
///
/// `hdbscan-rs` supplies the exact Euclidean parts: the core distances, the
/// mutual-reachability minimum spanning tree, and the k-d tree that prediction searches.
/// Everything after the spanning tree is ported from hdbscan 0.8.44's source: the
/// single-linkage tree, the condensed tree, excess-of-mass or leaf selection, the labels,
/// the membership probabilities, and `approximate_predict`. `hdbscan-rs`'s condensed tree
/// differs from hdbscan's, so we do not use it. See the crate docs for the parity results.
pub struct Hdbscan {
    min_cluster_size: usize,
    min_samples: Option<usize>,
    selection: Selection,
    fitted: Option<Fitted>,
}

/// What a fit leaves behind: the clustering, and what `predict` needs.
struct Fitted {
    dim: usize,
    /// The `min_samples` in use (at most `n - 1`).
    min_samples: usize,
    /// Each training point's core distance, the `min_samples`-th nearest (self included).
    core: Vec<f64>,
    tree: BoundedKdTree,
    clustering: Clustering,
}

impl Hdbscan {
    /// HDBSCAN with `min_cluster_size` (BERTopic's default is 10), `min_samples` equal to
    /// it, and excess-of-mass selection.
    pub fn new(min_cluster_size: usize) -> Self {
        Hdbscan {
            min_cluster_size,
            min_samples: None,
            selection: Selection::Eom,
            fitted: None,
        }
    }

    /// Set `min_samples` (the neighbourhood size for core distances). It defaults to
    /// `min_cluster_size`, as in hdbscan.
    pub fn with_min_samples(mut self, min_samples: usize) -> Self {
        self.min_samples = Some(min_samples);
        self
    }

    /// Choose clusters by excess of mass (the default) or by leaves.
    pub fn with_selection(mut self, selection: Selection) -> Self {
        self.selection = selection;
        self
    }

    /// Cluster labels from the last fit, `-1` for outliers.
    pub fn labels(&self) -> Option<&[Topic]> {
        self.fitted.as_ref().map(|f| f.clustering.labels.as_slice())
    }

    /// Membership probabilities from the last fit (hdbscan's `probabilities_`).
    pub fn probabilities(&self) -> Option<&[f64]> {
        self.fitted
            .as_ref()
            .map(|f| f.clustering.probabilities.as_slice())
    }

    /// The condensed tree from the last fit, as hdbscan's `condensed_tree_` rows.
    pub fn condensed_tree(&self) -> Option<&[CondensedRow]> {
        self.fitted.as_ref().map(|f| f.clustering.rows.as_slice())
    }

    /// Fit from a precomputed single-linkage tree over `x`, in scipy's layout, instead of
    /// computing the mutual-reachability tree. This is hdbscan's `single_linkage_tree_`
    /// as an input, so the cluster extraction can be checked against hdbscan on the same
    /// tree. `merges` must have `x.rows() - 1` entries.
    pub fn fit_linkage(&mut self, x: &Matrix, merges: &[Merge]) -> Result<()> {
        let n = self.check(x)?;
        if merges.len() + 1 != n && n >= 2 {
            return Err(Error::Shape(format!(
                "{} merges for {n} points",
                merges.len()
            )));
        }
        let k = self.effective_min_samples(n);
        self.build(to_array(x), merges, k);
        Ok(())
    }

    /// hdbscan's `approximate_predict`: the label and membership strength of each row of
    /// `x` in the fitted clustering. Points with no cluster nearby get `-1` and `0`.
    pub fn approximate_predict(&self, x: &Matrix) -> Result<(Vec<Topic>, Vec<f64>)> {
        let f = self.fitted.as_ref().ok_or(Error::NotFitted("Hdbscan"))?;
        if x.cols() != f.dim {
            return Err(Error::Shape(format!(
                "{} columns for data with {} features",
                x.cols(),
                f.dim
            )));
        }
        let c = &f.clustering;
        let k = f.min_samples;
        let mut labels = Vec::with_capacity(x.rows());
        let mut probs = Vec::with_capacity(x.rows());
        for row in x.iter_rows() {
            if c.rows.is_empty() {
                labels.push(-1);
                probs.push(0.0);
                continue;
            }
            let query: Vec<f64> = row.iter().map(|&v| f64::from(v)).collect();
            // `_find_neighbor_and_lambda`: the nearest point in mutual reachability.
            let neighbours = f.tree.query_knn(&query, 2 * k);
            if neighbours.len() <= k {
                return Err(Error::Other(format!(
                    "{} training points, need more than {k}",
                    neighbours.len()
                )));
            }
            let point_core = neighbours[k].0;
            let (mut best_mr, mut nearest) = (f64::INFINITY, neighbours[0].1);
            for &(dist, j) in &neighbours {
                let mr = f.core[j].max(point_core).max(dist);
                if mr < best_mr {
                    best_mr = mr;
                    nearest = j;
                }
            }
            let lambda = if best_mr > 0.0 {
                1.0 / best_mr
            } else {
                f64::MAX
            };
            // `_find_cluster_and_probability`: climb while the cluster is born at or above lambda.
            let mut potential = c.point_parent[nearest];
            if c.point_lambda[nearest] > lambda {
                loop {
                    let parent = c.cluster_parent[potential];
                    // Stop at the root, or where the cluster was born below `lambda` (or is NaN).
                    let born_at_or_above = c.cluster_lambda[potential] >= lambda;
                    if parent == usize::MAX || !born_at_or_above {
                        break;
                    }
                    potential = parent;
                }
            }
            let label = c.cluster_label[potential];
            let prob = if label >= 0 {
                let max_lambda = c.cluster_max_lambda[potential];
                if max_lambda > 0.0 {
                    lambda.min(max_lambda) / max_lambda
                } else {
                    1.0
                }
            } else {
                0.0
            };
            labels.push(label);
            probs.push(prob);
        }
        Ok((labels, probs))
    }

    fn check(&self, x: &Matrix) -> Result<usize> {
        if self.min_cluster_size < 2 {
            return Err(Error::Param("min_cluster_size must be at least 2".into()));
        }
        if self.min_samples == Some(0) {
            return Err(Error::Param("min_samples must be at least 1".into()));
        }
        if x.rows() == 0 {
            return Err(Error::Shape("no points to cluster".into()));
        }
        Ok(x.rows())
    }

    /// hdbscan's `min_samples = min(size - 1, min_samples)`, and at least 1.
    fn effective_min_samples(&self, n: usize) -> usize {
        self.min_samples
            .unwrap_or(self.min_cluster_size)
            .min(n.saturating_sub(1))
            .max(1)
    }

    fn build(&mut self, data: Array2<f64>, merges: &[Merge], k: usize) {
        let n = data.nrows();
        let rows = if n >= 2 {
            condense(merges, n, self.min_cluster_size)
        } else {
            Vec::new()
        };
        let selected = select(&rows, n, self.selection);
        let clustering = cluster(rows, n, &selected);
        let core = if n >= 2 {
            compute_core_distances(&data.view(), &Metric::Euclidean, k).to_vec()
        } else {
            vec![0.0; n]
        };
        let tree = BoundedKdTree::build(&data.view());
        self.fitted = Some(Fitted {
            dim: data.ncols(),
            min_samples: k,
            core,
            tree,
            clustering,
        });
    }
}

impl Default for Hdbscan {
    /// BERTopic's defaults: `min_cluster_size` 10.
    fn default() -> Self {
        Hdbscan::new(10)
    }
}

impl Clusterer for Hdbscan {
    fn fit_predict(&mut self, x: &Matrix) -> Result<Prediction> {
        let n = self.check(x)?;
        let k = self.effective_min_samples(n);
        let data = to_array(x);
        let merges = if n >= 2 {
            // Core distances use min_samples + 1 because hdbscan's core distance excludes the point itself.
            let (core, nn) =
                compute_core_distances_with_nn(&data.view(), &Metric::Euclidean, k + 1);
            let edges: Vec<(usize, usize, f64)> = auto_mst(
                &data.view(),
                &core.view(),
                &Metric::Euclidean,
                1.0,
                Some(&nn),
            )
            .iter()
            .map(|e| (e.u, e.v, e.weight))
            .collect();
            single_linkage(&edges, n)
        } else {
            Vec::new()
        };
        self.build(data, &merges, k);
        let f = self.fitted.as_ref().expect("just fitted");
        Ok(Prediction {
            topics: f.clustering.labels.clone(),
            probabilities: Some(
                f.clustering
                    .probabilities
                    .iter()
                    .map(|&p| p as f32)
                    .collect(),
            ),
        })
    }

    fn predict(&self, x: &Matrix) -> Result<Prediction> {
        let (topics, probs) = self.approximate_predict(x)?;
        Ok(Prediction {
            topics,
            probabilities: Some(probs.into_iter().map(|p| p as f32).collect()),
        })
    }
}

/// The matrix as the f64 array the hdbscan crate works on.
fn to_array(x: &Matrix) -> Array2<f64> {
    let data: Vec<f64> = x.data().iter().map(|&v| f64::from(v)).collect();
    Array2::from_shape_vec((x.rows(), x.cols()), data).expect("matrix shape is consistent")
}
