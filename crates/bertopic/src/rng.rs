//! NumPy's legacy random stream, so the documents BERTopic picks as representative
//! match the Python run: a Mersenne Twister seeded as `numpy.random.RandomState` is,
//! bounded integers drawn with masked rejection, and pandas' `groupby(...).sample`
//! with replacement.

use std::collections::BTreeMap;

use bertopic_core::Topic;

const N: usize = 624;
const M: usize = 397;
const MATRIX_A: u32 = 0x9908_b0df;
const UPPER: u32 = 0x8000_0000;
const LOWER: u32 = 0x7fff_ffff;

/// A Mersenne Twister seeded with NumPy's `init_genrand`.
pub(crate) struct Mt19937 {
    state: [u32; N],
    pos: usize,
}

impl Mt19937 {
    pub(crate) fn new(seed: u32) -> Mt19937 {
        let mut state = [0u32; N];
        state[0] = seed;
        for i in 1..N {
            let prev = state[i - 1];
            state[i] = 1_812_433_253u32.wrapping_mul(prev ^ (prev >> 30)).wrapping_add(i as u32);
        }
        Mt19937 { state, pos: N }
    }

    fn regenerate(&mut self) {
        for i in 0..N {
            let y = (self.state[i] & UPPER) | (self.state[(i + 1) % N] & LOWER);
            let mut next = self.state[(i + M) % N] ^ (y >> 1);
            if y & 1 == 1 {
                next ^= MATRIX_A;
            }
            self.state[i] = next;
        }
        self.pos = 0;
    }

    pub(crate) fn next_u32(&mut self) -> u32 {
        if self.pos == N {
            self.regenerate();
        }
        let mut y = self.state[self.pos];
        self.pos += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^= y >> 18;
        y
    }

    /// A uniform integer in `0..=max`, drawn the way NumPy's legacy `randint` does:
    /// mask to the smallest covering bit pattern and reject values above `max`. A
    /// range of one takes no draw.
    pub(crate) fn below_inclusive(&mut self, max: u32) -> u32 {
        if max == 0 {
            return 0;
        }
        let mask = u32::MAX >> max.leading_zeros();
        loop {
            let v = self.next_u32() & mask;
            if v <= max {
                return v;
            }
        }
    }
}

/// The row indices that pandas' `df.groupby("Topic").sample(n=n, replace=True,
/// random_state=seed).drop_duplicates()` keeps, in its order. Groups are visited in
/// ascending topic order and share one generator; a repeated row keeps its first
/// draw.
pub(crate) fn sample_by_topic(topics: &[Topic], n: usize, seed: u32) -> Vec<usize> {
    let mut groups: BTreeMap<Topic, Vec<usize>> = BTreeMap::new();
    for (row, &topic) in topics.iter().enumerate() {
        groups.entry(topic).or_default().push(row);
    }
    let mut rng = Mt19937::new(seed);
    let mut seen = vec![false; topics.len()];
    let mut kept = Vec::new();
    for rows in groups.values() {
        let max = (rows.len() - 1) as u32;
        for _ in 0..n {
            let row = rows[rng.below_inclusive(max) as usize];
            if !seen[row] {
                seen[row] = true;
                kept.push(row);
            }
        }
    }
    kept
}

#[cfg(test)]
mod tests {
    use super::*;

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
