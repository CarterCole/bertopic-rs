//! NumPy's legacy random stream, so the documents BERTopic picks as representative
//! match the Python run: a Mersenne Twister seeded as `numpy.random.RandomState` is,
//! bounded integers drawn with masked rejection, and pandas' `groupby(...).sample`
//! with replacement.
//!
//! The generator now lives in `bertopic_core::rng`; this module keeps the pipeline's
//! check against pandas.

pub(crate) use bertopic_core::rng::sample_by_topic;

#[cfg(test)]
mod tests {
    use super::*;
    use bertopic_core::Topic;
    use bertopic_core::rng::Mt19937;

    #[test]
    fn mersenne_twister_matches_the_reference_stream() {
        // The reference MT19937 output for init_genrand(5489).
        assert_eq!(Mt19937::new(5489).next_u32(), 3_499_211_612);
    }

    #[test]
    fn sampling_matches_pandas_groupby_sample() {
        let m: serde_json::Value = bertopic_core::load_fixture("bertopic/methods.json").expect("methods fixture");
        let topics: Vec<Topic> = m["topics"].as_array().expect("topics").iter().map(|v| v.as_i64().expect("topic")).collect();
        let want: Vec<usize> = m["sample_ids"].as_array().expect("ids").iter().map(|v| v.as_u64().expect("id") as usize).collect();
        assert_eq!(sample_by_topic(&topics, 500, 42), want);
    }
}
