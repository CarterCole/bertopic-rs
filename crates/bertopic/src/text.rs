//! Text and sparse-row helpers: BERTopic's preprocessing, scikit-learn's default
//! tokenizer, and the cosine similarity of sparse and dense rows.

use bertopic_core::Csr;

/// BERTopic's `_preprocess_text`: newlines and tabs become spaces; for English only
/// ASCII letters, digits and spaces are kept; an empty document becomes `emptydoc`.
pub(crate) fn preprocess(doc: &str, english: bool) -> String {
    let mut text = String::with_capacity(doc.len());
    for c in doc.chars() {
        let c = if c == '\n' || c == '\t' { ' ' } else { c };
        if !english || c.is_ascii_alphanumeric() || c == ' ' {
            text.push(c);
        }
    }
    if text.is_empty() { "emptydoc".to_string() } else { text }
}

/// scikit-learn's default tokenizer (`token_pattern` `(?u)\b\w\w+\b` with `findall`):
/// the maximal runs of two or more word characters, in their original case. Used for
/// the window tokens of `approximate_distribution`, as the vectorizer's
/// `build_tokenizer()` gives them.
pub fn default_tokenize(doc: &str) -> Vec<&str> {
    let mut tokens = Vec::new();
    // (byte offset of the run's start, characters in the run so far)
    let mut run: Option<(usize, usize)> = None;
    for (i, c) in doc.char_indices() {
        if is_word(c) {
            run = Some(match run {
                Some((start, n)) => (start, n + 1),
                None => (i, 1),
            });
        } else if let Some((start, _)) = run.take().filter(|(_, n)| *n >= 2) {
            tokens.push(&doc[start..i]);
        }
    }
    if let Some((start, _)) = run.filter(|(_, n)| *n >= 2) {
        tokens.push(&doc[start..]);
    }
    tokens
}

fn is_word(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

/// Dot product of two sparse rows with sorted column indices.
pub(crate) fn dot_sparse(a: (&[usize], &[f64]), b: (&[usize], &[f64])) -> f64 {
    let (ai, av) = a;
    let (bi, bv) = b;
    let (mut i, mut j, mut sum) = (0, 0, 0.0);
    while i < ai.len() && j < bi.len() {
        match ai[i].cmp(&bi[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                sum += av[i] * bv[j];
                i += 1;
                j += 1;
            }
        }
    }
    sum
}

/// Euclidean norm of a row's values.
pub(crate) fn norm(values: &[f64]) -> f64 {
    values.iter().map(|v| v * v).sum::<f64>().sqrt()
}

/// Cosine similarity of two sparse rows given their norms; 0 when either is zero.
pub(crate) fn cosine_sparse(a: (&[usize], &[f64]), norm_a: f64, b: (&[usize], &[f64]), norm_b: f64) -> f64 {
    if norm_a == 0.0 || norm_b == 0.0 {
        0.0
    } else {
        dot_sparse(a, b) / (norm_a * norm_b)
    }
}

/// Cosine similarity of two dense rows; 0 when either is zero.
pub(crate) fn cosine_dense(a: &[f64], b: &[f64]) -> f64 {
    let dot: f64 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let (na, nb) = (norm(a), norm(b));
    if na == 0.0 || nb == 0.0 { 0.0 } else { dot / (na * nb) }
}

/// The condensed `1 - cosine` distances between the given rows of `c`, without making the
/// rows dense: row `i` is spread into a buffer and each later row's entries look it up.
/// Columns are strictly increasing in each row, so a dot product adds the same nonzero
/// products in the same order as the sum over every column does, and each norm is the
/// same sum of squares. The distances are therefore those of [`cosine_dense`] on the
/// dense rows, to the bit (the zero products that sum skips can only change the sign of
/// a zero dot product, and `1 - 0` is `1 - -0`).
pub(crate) fn sparse_cosine_distances(c: &Csr, rows: std::ops::Range<usize>) -> Vec<f64> {
    let (from, n) = (rows.start, rows.len());
    let norms: Vec<f64> = rows.map(|r| norm(c.row(r).1)).collect();
    let mut condensed = Vec::with_capacity(n * n.saturating_sub(1) / 2);
    let mut spread = vec![0.0f64; c.cols()];
    for i in 0..n {
        let (ii, iv) = c.row(from + i);
        for (&k, &v) in ii.iter().zip(iv) {
            spread[k] = v;
        }
        for j in i + 1..n {
            let (ji, jv) = c.row(from + j);
            let dot: f64 = ji.iter().zip(jv).map(|(&k, &y)| spread[k] * y).sum();
            let (na, nb) = (norms[i], norms[j]);
            let cosine = if na == 0.0 || nb == 0.0 { 0.0 } else { dot / (na * nb) };
            condensed.push(1.0 - cosine);
        }
        for &k in ii {
            spread[k] = 0.0;
        }
    }
    condensed
}

/// The best `n` words of each row of `c` (topics x vocabulary), best first, as
/// BERTopic's `_extract_words_per_topic` builds them: a row with fewer than `n`
/// positive entries is padded with `("", 1e-5)`. Ties are broken by column order.
pub(crate) fn top_words(c: &Csr, words: &[String], n: usize) -> Vec<Vec<(String, f32)>> {
    (0..c.rows())
        .map(|r| {
            let (idx, val) = c.row(r);
            let mut entries: Vec<(usize, f64)> = idx
                .iter()
                .copied()
                .zip(val.iter().copied())
                .filter(|(_, v)| *v > 0.0)
                .collect();
            // Best first, ties by column: a strict order, so selecting the best `n` before
            // sorting them gives the same words as sorting everything.
            let order = |a: &(usize, f64), b: &(usize, f64)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
            if entries.len() > n {
                entries.select_nth_unstable_by(n, order);
                entries.truncate(n);
            }
            entries.sort_by(order);
            let mut out: Vec<(String, f32)> = entries
                .into_iter()
                .map(|(j, v)| (words[j].clone(), v as f32))
                .collect();
            while out.len() < n {
                out.push((String::new(), 1e-5));
            }
            out
        })
        .collect()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A sparse matrix with a fixed pseudo-random pattern, including negative values (as
    /// bm25 weighting can give) and an empty row (row 2).
    pub(crate) fn sparse(rows: usize, cols: usize, seed: u64) -> Csr {
        let mut state = seed;
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) as f64 / (1u64 << 31) as f64
        };
        let dense: Vec<Vec<f64>> = (0..rows)
            .map(|r| {
                (0..cols)
                    .map(|_| {
                        let x = next();
                        if r == 2 || x < 0.7 { 0.0 } else { (next() - 0.2) * 3.0 }
                    })
                    .collect()
            })
            .collect();
        Csr::from_dense(&dense, cols).unwrap()
    }

    #[test]
    fn sparse_distances_are_the_dense_ones_to_the_bit() {
        let c = sparse(12, 300, 7);
        let dense = c.to_dense();
        for from in [0, 1] {
            let got = sparse_cosine_distances(&c, from..c.rows());
            let mut want = Vec::new();
            for i in from..c.rows() {
                for j in i + 1..c.rows() {
                    want.push(1.0 - cosine_dense(&dense[i], &dense[j]));
                }
            }
            assert_eq!(got.len(), want.len());
            for (k, (g, w)) in got.iter().zip(&want).enumerate() {
                assert_eq!(g.to_bits(), w.to_bits(), "pair {k}: {g} vs {w}");
            }
        }
    }

    #[test]
    fn tokenizer_matches_scikit_learn_default_pattern() {
        assert_eq!(default_tokenize("A cat, a DOG; it's 42 o'clock_x"), vec!["cat", "DOG", "it", "42", "clock_x"]);
        assert_eq!(default_tokenize(""), Vec::<&str>::new());
        assert_eq!(default_tokenize("a b c"), Vec::<&str>::new());
        assert_eq!(default_tokenize("é ok"), vec!["ok"]);
    }

    #[test]
    fn preprocess_english_and_other() {
        assert_eq!(preprocess("Hi, there!\nBye\tnow.", true), "Hi there Bye now");
        assert_eq!(preprocess("Hi, there!\nBye", false), "Hi, there! Bye");
        assert_eq!(preprocess("", true), "emptydoc");
        assert_eq!(preprocess("!!!", true), "emptydoc");
    }

    #[test]
    fn top_words_select_as_a_full_sort_does() {
        // Many ties: the best n must be the full sort's first n, ties by column.
        let values: Vec<f64> = (0..200).map(|j| f64::from((j * 37 % 11) as u32) * 0.5).collect();
        let row = Csr::from_dense(std::slice::from_ref(&values), values.len()).unwrap();
        let words: Vec<String> = (0..values.len()).map(|j| format!("w{j}")).collect();
        let mut full: Vec<(usize, f64)> = values.iter().copied().enumerate().filter(|(_, v)| *v > 0.0).collect();
        full.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        for n in [0, 1, 5, 30, 181, 300] {
            let got = top_words(&row, &words, n).remove(0);
            let mut want: Vec<(String, f32)> = full.iter().take(n).map(|&(j, v)| (format!("w{j}"), v as f32)).collect();
            while want.len() < n {
                want.push((String::new(), 1e-5));
            }
            assert_eq!(got, want, "n = {n}");
        }
    }
}
