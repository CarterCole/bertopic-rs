//! NumPy's legacy `RandomState` (MT19937), which BERTopic's random choices come from.
//!
//! BERTopic samples each topic's documents with `groupby("Topic").sample(n, replace=True,
//! random_state=42)`. pandas then calls `RandomState(42).choice(group_size, size=n,
//! replace=True)` once per group, in topic order, with one generator shared by all the
//! groups. NumPy's legacy `choice` draws each index as a masked-rejection bounded integer
//! on 32-bit outputs, which is what this module reproduces.

use std::collections::BTreeMap;

use crate::{Error, Result, Topic};

const N: usize = 624;
const M: usize = 397;
const MATRIX_A: u32 = 0x9908_b0df;
const UPPER_MASK: u32 = 0x8000_0000;
const LOWER_MASK: u32 = 0x7fff_ffff;

/// The Mersenne Twister as NumPy seeds and draws it for `RandomState(seed)`.
#[derive(Clone, Debug)]
pub struct Mt19937 {
    state: [u32; N],
    pos: usize,
}

impl Mt19937 {
    /// The generator for an integer seed, as `numpy.random.RandomState(seed)`.
    pub fn new(seed: u32) -> Mt19937 {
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
            let y = (self.state[i] & UPPER_MASK) | (self.state[(i + 1) % N] & LOWER_MASK);
            let mut next = self.state[(i + M) % N] ^ (y >> 1);
            if y & 1 == 1 {
                next ^= MATRIX_A;
            }
            self.state[i] = next;
        }
        self.pos = 0;
    }

    /// The next 32-bit output.
    pub fn next_u32(&mut self) -> u32 {
        if self.pos >= N {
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

    /// A uniform integer in `0..=range`, drawn as NumPy's legacy bounded integers are:
    /// the 32-bit output masked to the smallest all-ones value that covers `range`, and
    /// redrawn while above `range`. A `range` of 0 consumes no output.
    pub fn bounded(&mut self, range: u32) -> u32 {
        if range == 0 {
            return 0;
        }
        let mask = u32::MAX >> range.leading_zeros();
        loop {
            let value = self.next_u32() & mask;
            if value <= range {
                return value;
            }
        }
    }
}

/// `numpy.random.RandomState` `choice(n, size, replace=True)` as indices into `0..n`,
/// drawn from `rng` in order.
pub fn choice_with_replacement(rng: &mut Mt19937, n: usize, size: usize) -> Result<Vec<usize>> {
    if n == 0 {
        return Err(Error::Param("cannot sample from an empty group".into()));
    }
    let range = u32::try_from(n - 1).map_err(|_| Error::Param(format!("group of {n} documents is too large to sample")))?;
    Ok((0..size).map(|_| rng.bounded(range) as usize).collect())
}

/// The row indices that pandas' `df.groupby("Topic").sample(n=n, replace=True,
/// random_state=seed).drop_duplicates()` keeps, in its order. Groups are visited in
/// ascending topic order and share one generator; a repeated row keeps its first
/// draw.
pub fn sample_by_topic(topics: &[Topic], n: usize, seed: u32) -> Vec<usize> {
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
            let row = rows[rng.bounded(max) as usize];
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
    fn mersenne_twister_matches_the_reference_first_output() {
        // init_genrand(5489) is the reference generator's default seed.
        assert_eq!(Mt19937::new(5489).next_u32(), 3_499_211_612);
    }

    #[test]
    fn range_zero_consumes_nothing() {
        let mut a = Mt19937::new(42);
        let mut b = Mt19937::new(42);
        assert_eq!(a.bounded(0), 0);
        assert_eq!(a.next_u32(), b.next_u32());
    }

    #[test]
    fn bounded_stays_in_range() {
        let mut rng = Mt19937::new(1);
        assert!((0..1000).all(|_| rng.bounded(6) <= 6));
    }

    #[test]
    fn sampling_matches_pandas_groupby_sample() {
        let m: serde_json::Value = crate::test_support::load_fixture("bertopic/methods.json").expect("methods fixture");
        let topics: Vec<Topic> = m["topics"].as_array().expect("topics").iter().map(|v| v.as_i64().expect("topic")).collect();
        let want: Vec<usize> = m["sample_ids"].as_array().expect("ids").iter().map(|v| v.as_u64().expect("id") as usize).collect();
        assert_eq!(sample_by_topic(&topics, 500, 42), want);
    }
}
