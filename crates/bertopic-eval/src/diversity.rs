//! Topic diversity: how many different words the topics' top words use.

use std::collections::HashSet;

use bertopic_core::{Error, Result};

/// Topic diversity as OCTIS's `TopicDiversity` defines it: the number of distinct
/// words among each topic's first `topk` words, divided by `topk` times the number of
/// topics. It is 1 when no word repeats across topics and approaches 0 as the topics
/// share their words.
///
/// The topics are word lists, best first. Errors when there are no topics, when
/// `topk` is 0, and when a topic has fewer than `topk` words. OCTIS checks only the
/// first topic's length; this checks every topic.
pub fn topic_diversity<S: AsRef<str>>(topics: &[Vec<S>], topk: usize) -> Result<f64> {
    if topics.is_empty() {
        return Err(Error::Param(
            "topic diversity needs at least one topic".into(),
        ));
    }
    if topk == 0 {
        return Err(Error::Param("topk must be at least 1".into()));
    }
    let mut unique: HashSet<&str> = HashSet::new();
    for (i, topic) in topics.iter().enumerate() {
        if topic.len() < topk {
            return Err(Error::Param(format!(
                "topic {i} has {} words, fewer than topk {topk}",
                topic.len()
            )));
        }
        unique.extend(topic[..topk].iter().map(AsRef::as_ref));
    }
    Ok(unique.len() as f64 / (topk * topics.len()) as f64)
}

#[cfg(test)]
mod tests {
    use super::topic_diversity;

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
        assert!(topic_diversity(&[vec!["a"]], 2).is_err());
        assert!(topic_diversity::<&str>(&[], 2).is_err());
        assert!(topic_diversity(&[vec!["a"]], 0).is_err());
    }
}
