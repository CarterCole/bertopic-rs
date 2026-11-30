//! Agreement between two labelings of the same items: normalised mutual information
//! and the adjusted Rand index, computed as scikit-learn 1.9 computes them with its
//! defaults (arithmetic-mean normalisation for NMI).
//!
//! A labeling is a slice of labels of any type that can be hashed and compared, such
//! as topic ids or class names. Every label is an ordinary label here, including an
//! outlier topic such as BERTopic's `-1`; drop those items first to score the
//! clustered items only.

use std::collections::HashMap;
use std::hash::Hash;

use crate::error::{Error, Result};

/// Normalised mutual information between two labelings, with the arithmetic mean of
/// the two entropies as the normaliser (scikit-learn's default `average_method`).
///
/// 1 for identical partitions and 0 when the labelings share no information. When
/// both labelings are a single cluster, it is 1, as scikit-learn returns. Errors when
/// the lengths differ or the labelings are empty.
///
/// ```
/// use topic_coherence::normalized_mutual_info;
///
/// // The same partition under other names.
/// let nmi = normalized_mutual_info(&["a", "a", "b"], &[7, 7, -1]).unwrap();
/// assert!((nmi - 1.0).abs() < 1e-12);
/// ```
pub fn normalized_mutual_info<A, B>(labels_true: &[A], labels_pred: &[B]) -> Result<f64>
where
    A: Hash + Eq,
    B: Hash + Eq,
{
    let ct = Contingency::new(labels_true, labels_pred)?;
    if ct.rows.len() == 1 && ct.cols.len() == 1 {
        return Ok(1.0);
    }
    let n = ct.n as f64;
    let mi = mutual_information(&ct);
    if mi == 0.0 {
        return Ok(0.0);
    }
    let normalizer = 0.5 * (entropy(&ct.rows, n) + entropy(&ct.cols, n));
    Ok(mi / normalizer)
}

/// Adjusted Rand index between two labelings: 1 for identical partitions, about 0 for
/// random ones, and negative when they agree less than chance. It is computed from
/// the pair confusion matrix, as scikit-learn does, and is 1 when the labelings have
/// no disagreeing pairs. Errors when the lengths differ or the labelings are empty.
///
/// ```
/// use topic_coherence::adjusted_rand_index;
///
/// // Two 2x2 blocks crossed agree less than chance.
/// let ari = adjusted_rand_index(&[0, 0, 1, 1], &[0, 1, 0, 1]).unwrap();
/// assert!((ari + 0.5).abs() < 1e-12);
/// ```
pub fn adjusted_rand_index<A, B>(labels_true: &[A], labels_pred: &[B]) -> Result<f64>
where
    A: Hash + Eq,
    B: Hash + Eq,
{
    let ct = Contingency::new(labels_true, labels_pred)?;
    let n = i128::from(ct.n);
    let sum_squares: i128 = ct
        .cells
        .iter()
        .map(|&(_, _, c)| i128::from(c) * i128::from(c))
        .sum();
    let cross_cols: i128 = ct
        .cells
        .iter()
        .map(|&(_, j, c)| i128::from(c) * i128::from(ct.cols[j]))
        .sum();
    let cross_rows: i128 = ct
        .cells
        .iter()
        .map(|&(i, _, c)| i128::from(c) * i128::from(ct.rows[i]))
        .sum();
    // Pair confusion matrix as sklearn's pair_confusion_matrix builds it.
    let tp = sum_squares - n;
    let fp = cross_cols - sum_squares;
    let fn_ = cross_rows - sum_squares;
    let tn = n * n - fp - fn_ - sum_squares;
    if fn_ == 0 && fp == 0 {
        return Ok(1.0);
    }
    let numerator = 2 * (tp * tn - fn_ * fp);
    let denominator = (tp + fn_) * (fn_ + tn) + (tp + fp) * (fp + tn);
    Ok(numerator as f64 / denominator as f64)
}

/// The joint counts of two labelings: how many items have each (true, predicted)
/// pair, with the marginal counts.
struct Contingency {
    n: u64,
    /// Items per true class.
    rows: Vec<u64>,
    /// Items per predicted cluster.
    cols: Vec<u64>,
    /// (true class, cluster, count) for each pair that occurs.
    cells: Vec<(usize, usize, u64)>,
}

impl Contingency {
    fn new<A, B>(labels_true: &[A], labels_pred: &[B]) -> Result<Contingency>
    where
        A: Hash + Eq,
        B: Hash + Eq,
    {
        if labels_true.len() != labels_pred.len() {
            return Err(Error::LengthMismatch {
                true_len: labels_true.len(),
                pred_len: labels_pred.len(),
            });
        }
        if labels_true.is_empty() {
            return Err(Error::NoLabels);
        }
        let mut row_of: HashMap<&A, usize> = HashMap::new();
        let mut col_of: HashMap<&B, usize> = HashMap::new();
        let mut rows = Vec::new();
        let mut cols = Vec::new();
        let mut cell: HashMap<(usize, usize), u64> = HashMap::new();
        for (t, p) in labels_true.iter().zip(labels_pred) {
            let i = *row_of.entry(t).or_insert_with(|| {
                rows.push(0);
                rows.len() - 1
            });
            let j = *col_of.entry(p).or_insert_with(|| {
                cols.push(0);
                cols.len() - 1
            });
            rows[i] += 1;
            cols[j] += 1;
            *cell.entry((i, j)).or_insert(0) += 1;
        }
        let mut cells: Vec<(usize, usize, u64)> =
            cell.into_iter().map(|((i, j), c)| (i, j, c)).collect();
        cells.sort_unstable();
        Ok(Contingency {
            n: labels_true.len() as u64,
            rows,
            cols,
            cells,
        })
    }
}

/// Mutual information in nats, summed over the pairs that occur, as scikit-learn's
/// `mutual_info_score` sums it: terms below machine epsilon count as 0 and the total
/// is clipped at 0.
fn mutual_information(ct: &Contingency) -> f64 {
    if ct.rows.len() == 1 || ct.cols.len() == 1 {
        return 0.0;
    }
    let n = ct.n as f64;
    let ln_n = n.ln();
    let total: f64 = ct
        .cells
        .iter()
        .map(|&(i, j, c)| {
            let c = c as f64;
            let p = c / n;
            let outer = (ct.rows[i] * ct.cols[j]) as f64;
            let term = p * (c.ln() - ln_n) + p * (-outer.ln() + 2.0 * ln_n);
            if term.abs() < f64::EPSILON { 0.0 } else { term }
        })
        .sum();
    total.max(0.0)
}

/// Shannon entropy in nats of a labeling with these class counts out of `n` items
/// (0 for a single class).
fn entropy(counts: &[u64], n: f64) -> f64 {
    if counts.len() == 1 {
        return 0.0;
    }
    -counts
        .iter()
        .map(|&c| {
            let c = c as f64;
            (c / n) * (c.ln() - n.ln())
        })
        .sum::<f64>()
}

#[cfg(test)]
mod tests {
    use super::{adjusted_rand_index, normalized_mutual_info};
    use crate::Error;

    #[test]
    fn identical_and_relabelled_partitions_agree_perfectly() {
        let a = [0, 0, 1, 1, 2, 2, -1];
        let b = [5, 5, 3, 3, 9, 9, 7];
        assert!((normalized_mutual_info(&a, &b).unwrap() - 1.0).abs() < 1e-12);
        assert!((adjusted_rand_index(&a, &b).unwrap() - 1.0).abs() < 1e-12);
        assert_eq!(normalized_mutual_info(&[4, 4], &[9, 9]).unwrap(), 1.0);
    }

    #[test]
    fn crossed_pairs_give_known_values() {
        // Two 2x2 blocks crossed: no mutual information, ARI -1/2.
        let t = [0, 0, 1, 1];
        let p = [0, 1, 0, 1];
        assert_eq!(normalized_mutual_info(&t, &p).unwrap(), 0.0);
        assert!((adjusted_rand_index(&t, &p).unwrap() + 0.5).abs() < 1e-12);
    }

    #[test]
    fn single_cluster_against_many_has_no_information() {
        assert_eq!(normalized_mutual_info(&[0, 0, 0], &[1, 2, 3]).unwrap(), 0.0);
        assert_eq!(adjusted_rand_index(&[0, 0, 0], &[1, 2, 3]).unwrap(), 0.0);
    }

    #[test]
    fn labels_of_any_hashable_type() {
        let t = ["sport", "sport", "tech", "tech"];
        let p = [3u8, 3, 1, 2];
        let by_name = normalized_mutual_info(&t, &p).unwrap();
        let by_id = normalized_mutual_info(&[0, 0, 1, 1], &[3, 3, 1, 2]).unwrap();
        assert_eq!(by_name, by_id);
        assert_eq!(
            adjusted_rand_index(&t, &p).unwrap(),
            adjusted_rand_index(&[0, 0, 1, 1], &[3, 3, 1, 2]).unwrap()
        );
    }

    #[test]
    fn rejects_mismatched_or_empty_labelings() {
        assert_eq!(
            normalized_mutual_info(&[0, 1], &[0]),
            Err(Error::LengthMismatch {
                true_len: 2,
                pred_len: 1
            })
        );
        assert_eq!(
            adjusted_rand_index::<i32, i32>(&[], &[]),
            Err(Error::NoLabels)
        );
    }
}
