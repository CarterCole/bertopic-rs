//! BERTopic's `ClassTfidfTransformer` (`bertopic/vectorizers/_ctfidf.py`).
//!
//! Class-based TF-IDF treats each topic as one document. `fit` learns an idf per
//! term from the per-topic counts; `transform` l1-normalises each topic's counts,
//! optionally takes their square roots, and multiplies by the idf.

use bertopic_core::{Csr, Error, Result, Weighting};

/// The idf multiplier for words on a seed topic list, as BERTopic's `_c_tf_idf` sets it.
pub const SEED_TOPIC_MULTIPLIER: f64 = 1.2;

/// Class-based TF-IDF with BERTopic's options.
///
/// Fit on the topics' counts (topics x vocabulary) with `fit_transform`, or with
/// `fit` and then `transform`. Seed words act through a per-term idf multiplier:
/// build one with [`seed_multiplier`] or [`ClassTfidf::with_seed_words`], because
/// matching seed strings needs the vocabulary, which the `Weighting` trait does not
/// carry.
#[derive(Clone, Debug, Default)]
pub struct ClassTfidf {
    /// Use the BM25-inspired idf, `ln(1 + (avg - df + 0.5) / (df + 0.5))`, in place
    /// of `ln(avg / df + 1)` (`bm25_weighting`).
    pub bm25_weighting: bool,
    /// Take the square root of each l1-normalised count before weighting by idf
    /// (`reduce_frequent_words`).
    pub reduce_frequent_words: bool,
    multiplier: Option<Vec<f64>>,
    idf: Option<Vec<f64>>,
}

impl ClassTfidf {
    /// BERTopic's defaults: the c-TF-IDF formula with no seeds.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set `bm25_weighting`.
    pub fn with_bm25_weighting(mut self, on: bool) -> Self {
        self.bm25_weighting = on;
        self
    }

    /// Set `reduce_frequent_words`.
    pub fn with_reduce_frequent_words(mut self, on: bool) -> Self {
        self.reduce_frequent_words = on;
        self
    }

    /// Multiply each term's idf by `multiplier[j]` for vocabulary column `j`, as
    /// `ClassTfidfTransformer.fit(X, multiplier=...)` does. The length must equal the
    /// number of columns when fitting.
    pub fn with_multiplier(mut self, multiplier: Vec<f64>) -> Self {
        self.multiplier = Some(multiplier);
        self
    }

    /// Multiply the idf of each vocabulary word in `seed_words` by `seed_multiplier`
    /// (`seed_words` and `seed_multiplier` on BERTopic's transformer). Matching is
    /// exact.
    pub fn with_seed_words(
        self,
        vocabulary: &[String],
        seed_words: &[&str],
        seed_multiplier: f64,
    ) -> Self {
        self.with_multiplier(seed_multiplier_vector(
            vocabulary,
            seed_words,
            seed_multiplier,
            &[],
        ))
    }

    /// The fitted idf per term, or `None` before `fit`.
    pub fn idf(&self) -> Option<&[f64]> {
        self.idf.as_deref()
    }

    /// Learn the idf from per-topic counts (topics x vocabulary).
    ///
    /// The average topic length is `int(mean of the topic totals)`, truncated as
    /// BERTopic truncates it.
    pub fn fit(&mut self, counts: &Csr) -> Result<()> {
        let n_topics = counts.rows();
        let n_terms = counts.cols();
        if n_topics == 0 {
            return Err(Error::Shape(
                "no topics to fit class-based TF-IDF on".into(),
            ));
        }
        if let Some(m) = &self.multiplier
            && m.len() != n_terms
        {
            return Err(Error::Shape(format!(
                "multiplier of length {} for {n_terms} terms",
                m.len()
            )));
        }

        let mut df = vec![0.0f64; n_terms];
        let mut total = 0.0f64;
        for i in 0..n_topics {
            let (idx, vals) = counts.row(i);
            for (&j, &v) in idx.iter().zip(vals) {
                df[j] += v;
                total += v;
            }
        }
        let avg = (total / n_topics as f64).trunc();

        let mut idf: Vec<f64> = df
            .iter()
            .map(|&d| {
                if self.bm25_weighting {
                    (1.0 + ((avg - d + 0.5) / (d + 0.5))).ln()
                } else {
                    (avg / d + 1.0).ln()
                }
            })
            .collect();
        if let Some(m) = &self.multiplier {
            for (w, &k) in idf.iter_mut().zip(m) {
                *w *= k;
            }
        }
        self.idf = Some(idf);
        Ok(())
    }
}

impl Weighting for ClassTfidf {
    fn fit_transform(&mut self, counts: &Csr) -> Result<Csr> {
        self.fit(counts)?;
        self.transform(counts)
    }

    /// Weights for per-topic counts, using the fitted idf.
    fn transform(&self, counts: &Csr) -> Result<Csr> {
        let idf = self.idf.as_deref().ok_or(Error::NotFitted("ClassTfidf"))?;
        if counts.cols() != idf.len() {
            return Err(Error::Shape(format!(
                "{} terms for an idf fitted on {}",
                counts.cols(),
                idf.len()
            )));
        }
        let mut indptr = Vec::with_capacity(counts.rows() + 1);
        indptr.push(0);
        let mut indices = Vec::with_capacity(counts.nnz());
        let mut values = Vec::with_capacity(counts.nnz());
        for i in 0..counts.rows() {
            let (idx, vals) = counts.row(i);
            // scikit-learn's l1 normalisation divides by the sum of absolute values;
            // a row that sums to zero is left as it is.
            let norm: f64 = vals.iter().map(|v| v.abs()).sum();
            for (&j, &v) in idx.iter().zip(vals) {
                let mut w = if norm != 0.0 { v / norm } else { v };
                if self.reduce_frequent_words {
                    w = w.sqrt();
                }
                indices.push(j);
                values.push(w * idf[j]);
            }
            indptr.push(indices.len());
        }
        Csr::new(counts.rows(), counts.cols(), indptr, indices, values)
    }
}

/// The per-term idf multiplier BERTopic's `_c_tf_idf` builds from its seed options.
///
/// A word on `seed_topic_words` (the flattened `seed_topic_list`) gets
/// [`SEED_TOPIC_MULTIPLIER`] whatever else applies. Otherwise a word in `seed_words`
/// gets `seed_multiplier`, and any other word gets 1.
pub fn seed_multiplier(
    vocabulary: &[String],
    seed_words: &[&str],
    multiplier: f64,
    seed_topic_words: &[&str],
) -> Vec<f64> {
    seed_multiplier_vector(vocabulary, seed_words, multiplier, seed_topic_words)
}

fn seed_multiplier_vector(
    vocabulary: &[String],
    seed_words: &[&str],
    multiplier: f64,
    seed_topic_words: &[&str],
) -> Vec<f64> {
    vocabulary
        .iter()
        .map(|w| {
            if seed_topic_words.contains(&w.as_str()) {
                SEED_TOPIC_MULTIPLIER
            } else if seed_words.contains(&w.as_str()) {
                multiplier
            } else {
                1.0
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn counts(rows: &[&[f64]]) -> Csr {
        Csr::from_dense(
            &rows.iter().map(|r| r.to_vec()).collect::<Vec<_>>(),
            rows[0].len(),
        )
        .unwrap()
    }

    #[test]
    fn default_formula_by_hand() {
        // Topic totals 4 and 2: average 3. Term 0 has frequency 4, term 1 has frequency 2.
        let c = counts(&[&[3.0, 1.0], &[1.0, 1.0]]);
        let mut t = ClassTfidf::new();
        let w = t.fit_transform(&c).unwrap();
        let idf0 = (3.0f64 / 4.0 + 1.0).ln();
        let idf1 = (3.0f64 / 2.0 + 1.0).ln();
        assert!((w.get(0, 0) - 0.75 * idf0).abs() < 1e-12);
        assert!((w.get(0, 1) - 0.25 * idf1).abs() < 1e-12);
        assert!((w.get(1, 0) - 0.5 * idf0).abs() < 1e-12);
        assert!((w.get(1, 1) - 0.5 * idf1).abs() < 1e-12);
    }

    #[test]
    fn average_is_truncated_to_an_integer() {
        // Totals 4 and 3: mean 3.5, truncated to 3.
        let c = counts(&[&[4.0], &[3.0]]);
        let mut t = ClassTfidf::new();
        t.fit(&c).unwrap();
        assert!((t.idf().unwrap()[0] - (3.0f64 / 7.0 + 1.0).ln()).abs() < 1e-12);
    }

    #[test]
    fn bm25_and_reduce_options() {
        let c = counts(&[&[4.0, 0.0], &[1.0, 4.0]]);
        let mut t = ClassTfidf::new().with_bm25_weighting(true);
        t.fit(&c).unwrap();
        // Totals 4 and 5: mean 4.5, truncated to 4.
        let avg = 4.0f64;
        assert!((t.idf().unwrap()[0] - (1.0 + (avg - 5.0 + 0.5) / (5.0 + 0.5)).ln()).abs() < 1e-12);

        let mut r = ClassTfidf::new().with_reduce_frequent_words(true);
        let w = r.fit_transform(&c).unwrap();
        let mut plain = ClassTfidf::new();
        let p = plain.fit_transform(&c).unwrap();
        // Row 0 normalises to 1 at term 0, row 1 to 0.2; the square root applies before the idf.
        assert!((w.get(0, 0) - r.idf().unwrap()[0]).abs() < 1e-12);
        assert!((w.get(1, 0) - 0.2f64.sqrt() * r.idf().unwrap()[0]).abs() < 1e-12);
        assert!((p.get(1, 0) - 0.2 * plain.idf().unwrap()[0]).abs() < 1e-12);
    }

    #[test]
    fn seed_words_and_topic_seeds() {
        let vocab: Vec<String> = ["bread", "rain", "oven"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        assert_eq!(
            seed_multiplier(&vocab, &["bread"], 2.0, &[]),
            vec![2.0, 1.0, 1.0]
        );
        assert_eq!(
            seed_multiplier(&vocab, &["bread"], 2.0, &["oven"]),
            vec![2.0, 1.0, 1.2]
        );
        // A topic seed wins over a seed word on the same term.
        assert_eq!(
            seed_multiplier(&vocab, &["bread"], 2.0, &["bread"]),
            vec![1.2, 1.0, 1.0]
        );

        let c = counts(&[&[1.0, 1.0, 1.0], &[2.0, 0.0, 2.0]]);
        let plain = ClassTfidf::new().fit_transform(&c).unwrap();
        let mut seeded = ClassTfidf::new().with_seed_words(&vocab, &["bread"], 2.0);
        let w = seeded.fit_transform(&c).unwrap();
        assert!((w.get(0, 0) - 2.0 * plain.get(0, 0)).abs() < 1e-12);
        assert!((w.get(0, 1) - plain.get(0, 1)).abs() < 1e-12);
    }

    #[test]
    fn errors_before_fit_and_on_mismatch() {
        let c = counts(&[&[1.0, 2.0]]);
        assert!(matches!(
            ClassTfidf::new().transform(&c),
            Err(Error::NotFitted(_))
        ));
        let mut t = ClassTfidf::new();
        t.fit(&c).unwrap();
        assert!(matches!(
            t.transform(&counts(&[&[1.0]])),
            Err(Error::Shape(_))
        ));
        let mut bad = ClassTfidf::new().with_multiplier(vec![1.0]);
        assert!(matches!(bad.fit(&c), Err(Error::Shape(_))));
    }
}
