//! Tokenisation as scikit-learn's `CountVectorizer` does it by default.

/// Split `text` into tokens as scikit-learn's `CountVectorizer().build_analyzer()`
/// does: lowercase the text, then take each run of two or more word characters
/// (`\b\w\w+\b` in Python's regex). No stop words are removed, as BERTopic's default
/// vectorizer does not remove them.
///
/// A word character is a Unicode letter or digit, or `_`, as in Python's `\w`.
/// Python's and Rust's Unicode tables differ for a few exotic characters; for the
/// English and paraphrase texts in the fixtures the output is identical.
pub fn tokenize(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut current = String::new();
    let mut len = 0usize;
    // The trailing space flushes the last word.
    for c in text.to_lowercase().chars().chain(std::iter::once(' ')) {
        if c.is_alphanumeric() || c == '_' {
            current.push(c);
            len += 1;
        } else {
            if len >= 2 {
                tokens.push(std::mem::take(&mut current));
            }
            current.clear();
            len = 0;
        }
    }
    tokens
}

#[cfg(test)]
mod tests {
    use super::tokenize;

    #[test]
    fn follows_count_vectorizer_defaults() {
        assert_eq!(
            tokenize("The CAT, a bb_x 3d!"),
            ["the", "cat", "bb_x", "3d"]
        );
        assert_eq!(tokenize("it's  ok-ish"), ["it", "ok", "ish"]);
        assert_eq!(tokenize("café Été"), ["café", "été"]);
        assert!(tokenize("a I").is_empty());
        assert!(tokenize("").is_empty());
    }
}
