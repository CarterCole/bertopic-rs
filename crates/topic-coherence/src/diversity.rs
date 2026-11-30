//! Topic diversity: how many different words the topics' top words use.

use std::collections::HashSet;

use crate::error::{Error, Result};

/// Topic diversity as OCTIS's `TopicDiversity` defines it: the number of distinct
/// words among each topic's first `topk` words, divided by `topk` times the number of
/// topics. It is 1 when no word repeats across topics and approaches 0 as the topics
/// share their words.
///
/// The topics are word lists, best first, such as `&[Vec<String>]`. Errors when there
/// are no topics, when `topk` is 0, and when a topic has fewer than `topk` words.
/// OCTIS checks only the first topic's length; this checks every topic.
///
/// ```
/// use topic_coherence::topic_diversity;
///
/// let topics = [["cat", "dog", "pet"], ["stock", "market", "dog"]];
/// // 5 distinct words among 2 topics of 3.
/// assert_eq!(topic_diversity(&topics, 3).unwrap(), 5.0 / 6.0);
/// ```
pub fn topic_diversity<I, T, W>(topics: I, topk: usize) -> Result<f64>
where
    I: IntoIterator<Item = T>,
    T: IntoIterator<Item = W>,
    W: AsRef<str>,
{
    if topk == 0 {
        return Err(Error::ZeroParameter("topk"));
    }
    let mut unique: HashSet<String> = HashSet::new();
    let mut count = 0;
    for (i, topic) in topics.into_iter().enumerate() {
        let mut len = 0;
        for word in topic.into_iter().take(topk) {
            let word = word.as_ref();
            if !unique.contains(word) {
                unique.insert(word.to_owned());
            }
            len += 1;
        }
        if len < topk {
            return Err(Error::TopicTooShort {
                topic: i,
                len,
                topk,
            });
        }
        count += 1;
    }
    if count == 0 {
        return Err(Error::NoTopics);
    }
    Ok(unique.len() as f64 / (topk * count) as f64)
}

#[cfg(test)]
mod tests {
    use super::topic_diversity;
    use crate::Error;

    #[test]
    fn counts_distinct_top_words() {
        let topics = [vec!["a", "b", "c"], vec!["a", "d", "e"]];
        // Top 2 of each: a, b, a, d -> 3 distinct over 2 * 2.
        assert_eq!(topic_diversity(&topics, 2).unwrap(), 0.75);
        // Top 3: a, b, c, d, e -> 5 distinct over 3 * 2.
        assert!((topic_diversity(&topics, 3).unwrap() - 5.0 / 6.0).abs() < 1e-15);
        let same = [vec!["x", "y"], vec!["x", "y"]];
        assert_eq!(topic_diversity(&same, 2).unwrap(), 0.5);
    }

    #[test]
    fn rejects_short_topics_and_empty_input() {
        assert_eq!(
            topic_diversity([vec!["a", "b"], vec!["a"]], 2),
            Err(Error::TopicTooShort {
                topic: 1,
                len: 1,
                topk: 2
            })
        );
        assert_eq!(
            topic_diversity(Vec::<Vec<&str>>::new(), 2),
            Err(Error::NoTopics)
        );
        assert_eq!(
            topic_diversity([["a"]], 0),
            Err(Error::ZeroParameter("topk"))
        );
    }
}
