//! Text and sparse-row helpers: BERTopic's preprocessing, scikit-learn's default
//! tokenizer, and the cosine similarity of sparse and dense rows.

use bertopic_core::Csr;

/// BERTopic's `_preprocess_text`: newlines and tabs become spaces; for English only
/// ASCII letters, digits and spaces are kept; an empty document becomes `emptydoc`.
pub(crate) fn preprocess(doc: &str, english: bool) -> String {
    let spaced: String = doc
        .chars()
        .map(|c| if c == '\n' || c == '\t' { ' ' } else { c })
        .collect();
    let text: String = if english {
        spaced.chars().filter(|c| c.is_ascii_alphanumeric() || *c == ' ').collect()
    } else {
        spaced
    };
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
            entries.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            entries.truncate(n);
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
mod tests {
    use super::*;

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
}
