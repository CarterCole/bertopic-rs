# topic-coherence

Topic coherence for any topic model, with the numbers gensim gives.

`topic-coherence` scores topics (word lists, best word first) against reference texts
with the four measures of gensim's `CoherenceModel`: `u_mass`, `c_v`, `c_npmi` and
`c_uci`. It takes plain words, so the topics can come from LDA, NMF, BERTopic, hLDA or
anything else. It also has OCTIS's topic diversity and scikit-learn's NMI and adjusted
Rand index, for comparing a model's document labels with known classes. It has no
dependencies.

## Example

```rust
use topic_coherence::{CoherenceModel, Corpus, Measure, tokenize};

fn main() -> Result<(), topic_coherence::Error> {
    let docs = [
        "The cat chased the mouse around the house",
        "A dog and a cat slept in the house",
        "Stock prices fell as the market opened",
        "The market rallied and stock prices rose",
    ];
    // Tokenise the texts as the topic model did, and build the corpus once.
    let corpus: Corpus = docs.iter().map(|d| tokenize(d)).collect();

    // Topics from any model: word lists, best word first.
    let topics = [["cat", "house", "dog"], ["stock", "market", "prices"]];

    // One corpus serves every measure and every topic set.
    for measure in Measure::ALL {
        let coherence = CoherenceModel::new(&corpus, measure).score(&topics)?;
        println!("{measure}: {:.3} (per topic {:.3?})", coherence.mean, coherence.per_topic);
    }

    // Parameters are gensim's: topn 20, window 110 for c_v and 10 for c_npmi and c_uci.
    let npmi = CoherenceModel::new(&corpus, Measure::CNpmi)
        .with_topn(10)
        .with_window_size(5)
        .score(&topics)?;
    assert_eq!(npmi.per_topic.len(), 2);
    Ok(())
}
```

## Compared with gensim

| gensim 4.4 | topic-coherence |
|---|---|
| `Dictionary(texts)` and `texts` | `Corpus::new(&texts)` |
| `CoherenceModel(topics=topics, texts=texts, dictionary=dictionary, coherence="c_npmi")` | `CoherenceModel::new(&corpus, Measure::CNpmi)` |
| `topn=10`, `window_size=5` | `.with_topn(10)`, `.with_window_size(5)` |
| `get_coherence_per_topic()`, `get_coherence()` | `.score(&topics)?` gives `per_topic` and `mean` |

The values are gensim's, not an approximation of them. The repository's parity tests
compare every per-topic and aggregate value with gensim 4.4.0 on a 240-document corpus
(three topic sets, all four measures) and on a small corpus built to reach gensim's
edge cases. The largest difference is 2.1e-14. NMI and ARI match scikit-learn 1.9.1 to
1.1e-16.

At scale, it is much faster than gensim. On 20 Newsgroups (18,331 documents, 3.4 million
tokens, 134,410 distinct words) with 217 BERTopic topics of 10 words, on an Apple M4
Max:

| Measure | gensim 4.4, one process | topic-coherence | Largest difference |
|---|---|---|---|
| `u_mass` | 0.86 s | 19 ms | 5.3e-15 |
| `c_npmi` | 8.2 s | 13 ms | 2.8e-16 |
| `c_uci` | 8.2 s | 12 ms | 2.7e-15 |
| `c_v` | 15.1 s | 20 ms | 4.4e-16 |

Building the corpus once takes another 64 ms. gensim's default of several processes
was no faster on this corpus (1.1 s to 15.0 s). This was a single measured run, not one
of the repository's tests.

Where gensim does something unusual, this crate does the same, and the crate docs list
each case. The main one: gensim's sliding window clears a repeated word when its first
copy leaves the window, even if another copy is still in it, so the counts differ from
an idealised sliding window's. Others: topic words absent from the texts are dropped,
topics are cut to `topn` only when the first topic is longer than `topn`, and a text
shorter than the window counts as one window.

What differs: the topics are words, not dictionary ids. The corpus is built once and
reused across measures and topic sets. Counting tracks each word's runs of windows
rather than visiting every pair in every window, and keeps counts only for word pairs
that share a topic. Not included: `c_w2v`, gensim model inputs, and multi-process
counting.

## License

Apache-2.0.
