//! Parity with BERTopic 0.17.4, on the Python outputs in `fixtures/` (see
//! `pyref/bertopic-represent.py`) and `fixtures/shared/pipeline.json`.

mod common;

use std::collections::BTreeSet;

use bertopic_core::{Representation, Topic, TopicWords};
use bertopic_represent::rng::{Mt19937, choice_with_replacement};
use bertopic_represent::{Chain, KeyBertInspired, MaximalMarginalRelevance, mmr, representative_docs};
use common::{Corpus, assert_topic_words, candidates_of, fixture, topic_words_of};

/// The Python outputs for KeyBERTInspired use the same words in the same order and
/// scores that BERTopic's own code gives, so the tolerance is only f32 rounding.
const SCORE_TOL: f64 = 1e-5;

#[test]
fn random_draws_match_numpy_choice() {
    let rng = fixture("bertopic-represent/rng.json");
    let seed = rng["seed"].as_u64().unwrap() as u32;
    for case in rng["choice"].as_array().unwrap() {
        let (n, size) = (case["n"].as_u64().unwrap() as usize, case["size"].as_u64().unwrap() as usize);
        let want: Vec<usize> = case["draws"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
        let got = choice_with_replacement(&mut Mt19937::new(seed), n, size).unwrap();
        assert_eq!(got, want, "choice({n}, {size})");
    }
}

#[test]
fn sampled_documents_match_pandas_groupby_sample() {
    let corpus = Corpus::load();
    let rng = fixture("bertopic-represent/rng.json");
    corpus.with_ctx(false, |ctx| {
        for variant in rng["sampling"].as_array().unwrap() {
            let nr_samples = variant["nr_samples"].as_u64().unwrap() as usize;
            let repr = representative_docs(ctx, nr_samples, 5).unwrap();
            let want = variant["unique"].as_object().unwrap();
            for (row, topic) in repr.topic_ids.iter().enumerate() {
                let expected: Vec<usize> = want[&topic.to_string()].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
                assert_eq!(repr.sampled[row], expected, "nr_samples {nr_samples}, topic {topic}: unique draws");
            }
        }
    });
}

#[test]
fn representative_documents_match_bertopic() {
    let corpus = Corpus::load();
    let reps = fixture("bertopic-represent/representative.json");
    corpus.with_ctx(false, |ctx| {
        for (name, variant) in reps["variants"].as_object().unwrap() {
            let nr_samples = variant["nr_samples"].as_u64().unwrap() as usize;
            let nr_repr_docs = variant["nr_repr_docs"].as_u64().unwrap() as usize;
            let repr = representative_docs(ctx, nr_samples, nr_repr_docs).unwrap();
            for (row, topic) in repr.topic_ids.iter().enumerate() {
                let want: BTreeSet<usize> = variant["representative_doc_ids"][topic.to_string()]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_u64().unwrap() as usize)
                    .collect();
                let got: BTreeSet<usize> = repr.documents[row].iter().copied().collect();
                assert_eq!(got, want, "{name}: representative documents of topic {topic}");
            }
        }
    });
}

#[test]
fn keybert_matches_pipeline_words_with_bertopic_candidates() {
    let corpus = Corpus::load();
    let keybert = fixture("bertopic-represent/keybert.json");
    let candidates = candidates_of(&keybert["variants"]["default"]["candidates"]);
    let got = corpus.with_ctx(false, |ctx| KeyBertInspired::default().extract_with_candidates(ctx, &candidates).unwrap());
    assert_topic_words(&got, &corpus.pipeline["topic_words"]["KeyBERT"], SCORE_TOL, "pipeline KeyBERT");
}

#[test]
fn keybert_with_other_parameters_matches_bertopic() {
    let corpus = Corpus::load();
    let keybert = fixture("bertopic-represent/keybert.json");
    let small = KeyBertInspired { top_n_words: 5, nr_repr_docs: 3, nr_samples: 50, nr_candidate_words: 40, random_state: 7 };
    let candidates = candidates_of(&keybert["variants"]["small"]["candidates"]);
    let got = corpus.with_ctx(false, |ctx| small.extract_with_candidates(ctx, &candidates).unwrap());
    assert_topic_words(&got, &keybert["variants"]["small"]["words"], SCORE_TOL, "small KeyBERT");
}

#[test]
fn keybert_with_precomputed_embeddings_matches_bertopic() {
    let corpus = Corpus::load();
    let keybert = fixture("bertopic-represent/keybert.json");
    let candidates = candidates_of(&keybert["variants"]["default_precomputed"]["candidates"]);
    let got = corpus.with_ctx(true, |ctx| KeyBertInspired::default().extract_with_candidates(ctx, &candidates).unwrap());
    assert_topic_words(&got, &keybert["variants"]["default_precomputed"]["words"], SCORE_TOL, "precomputed KeyBERT");
}

#[test]
fn default_candidates_differ_from_bertopic_only_by_ties_at_the_cut() {
    let corpus = Corpus::load();
    let keybert = fixture("bertopic-represent/keybert.json");
    let bertopic = candidates_of(&keybert["variants"]["default"]["candidates"]);
    let index = corpus.word_index();
    let ours = corpus.with_ctx(false, |ctx| KeyBertInspired::default().candidate_words(ctx).unwrap());
    let mut differing = Vec::new();
    for (row, topic) in corpus.topic_ids.iter().enumerate() {
        let (theirs, mine) = (&bertopic[topic], &ours[topic]);
        assert_eq!(theirs.len(), mine.len(), "topic {topic}: candidate count");
        assert_eq!(theirs.iter().filter(|w| w.is_empty()).count(), mine.iter().filter(|w| w.is_empty()).count(), "topic {topic}: padding");
        let theirs: BTreeSet<&str> = theirs.iter().map(String::as_str).filter(|w| !w.is_empty()).collect();
        let mine: BTreeSet<&str> = mine.iter().map(String::as_str).filter(|w| !w.is_empty()).collect();
        let score = |word: &str| corpus.c_tf_idf.get(row, index[word]);
        // Swapping a word for another of exactly the same c-TF-IDF score is the only
        // difference a tie at the cut can make.
        let mut only_bertopic: Vec<f64> = theirs.difference(&mine).map(|w| score(w)).collect();
        let mut only_ours: Vec<f64> = mine.difference(&theirs).map(|w| score(w)).collect();
        only_bertopic.sort_by(f64::total_cmp);
        only_ours.sort_by(f64::total_cmp);
        assert_eq!(only_bertopic, only_ours, "topic {topic}: candidates differ beyond ties at the cut");
        if !only_bertopic.is_empty() {
            differing.push(topic);
        }
    }
    eprintln!("topics whose candidate words differ from BERTopic's at a tie: {differing:?}");
}

#[test]
fn keybert_runs_from_its_own_candidates() {
    let corpus = Corpus::load();
    let got = corpus.with_ctx(false, |ctx| KeyBertInspired::default().refine(ctx).unwrap());
    assert_eq!(got.len(), corpus.topic_ids.len());
    assert!(got.values().all(|words| words.len() == 10));
}

#[test]
fn mmr_selection_matches_bertopic_mmr_function() {
    let corpus = Corpus::load();
    let mmr_fixture = fixture("bertopic-represent/mmr.json");
    let embedder = &corpus.lookup;
    for case in mmr_fixture["pure"].as_array().unwrap() {
        let diversity = case["diversity"].as_f64().unwrap();
        let top_n = case["top_n"].as_u64().unwrap() as usize;
        for (topic, words) in topic_words_of(&mmr_fixture["base_words"]) {
            let words: Vec<String> = words.into_iter().map(|(w, _)| w).collect();
            let refs: Vec<&str> = words.iter().map(String::as_str).collect();
            let word_emb = bertopic_core::Embedder::embed(embedder, &refs).unwrap();
            let joined = words.join(" ");
            let doc = bertopic_core::Embedder::embed(embedder, &[joined.as_str()]).unwrap();
            let got = mmr(doc.row(0), &word_emb, &words, diversity, top_n).unwrap();
            let want: Vec<String> = case["selected"][topic.to_string()].as_array().unwrap().iter().map(|w| w.as_str().unwrap().to_string()).collect();
            assert_eq!(got, want, "diversity {diversity}, topic {topic}");
        }
    }
}

#[test]
fn mmr_class_matches_bertopic_on_bertopics_candidates() {
    let corpus = Corpus::load();
    let mmr_fixture = fixture("bertopic-represent/mmr.json");
    let base = topic_words_of(&mmr_fixture["base_words"]);
    for diversity in ["0.3", "0.1"] {
        let model = MaximalMarginalRelevance { diversity: diversity.parse().unwrap(), top_n_words: 10 };
        let got: TopicWords = corpus.with_ctx(false, |ctx| model.extract(ctx, &base).unwrap());
        assert_topic_words(&got, &mmr_fixture["diversity"][diversity], SCORE_TOL, &format!("MMR {diversity}"));
    }
}

/// A stage that keeps the first `n` words of each topic: a stand-in for a later stage
/// that needs no embeddings, so the chain test does not depend on the fixtures.
struct FirstWords(usize);

impl Representation for FirstWords {
    fn extract(&self, _ctx: &bertopic_core::TopicContext<'_>, current: &TopicWords) -> bertopic_core::Result<TopicWords> {
        Ok(current.iter().map(|(&topic, words)| (topic, words.iter().take(self.0).cloned().collect())).collect())
    }
}

#[test]
fn chain_applies_its_stages_in_order() {
    let corpus = Corpus::load();
    let base = topic_words_of(&fixture("bertopic-represent/mmr.json")["base_words"]);
    let first = MaximalMarginalRelevance { diversity: 0.3, top_n_words: 10 };
    let chain = Chain::new(vec![Box::new(first.clone()), Box::new(FirstWords(5))]);
    corpus.with_ctx(false, |ctx| {
        let stepwise = FirstWords(5).extract(ctx, &first.extract(ctx, &base).unwrap()).unwrap();
        let chained = chain.extract(ctx, &base).unwrap();
        assert_eq!(chained, stepwise);
        assert!(chained.values().all(|words| words.len() == 5));
        let empty = Chain::default().extract(ctx, &base).unwrap();
        assert_eq!(empty, base);
    });
}

#[test]
fn representative_docs_reject_bad_parameters() {
    let corpus = Corpus::load();
    corpus.with_ctx(false, |ctx| {
        assert!(representative_docs(ctx, 0, 5).is_err());
        assert!(representative_docs(ctx, 500, 0).is_err());
    });
}

#[test]
fn keybert_needs_an_embedder() {
    let corpus = Corpus::load();
    let docs: Vec<&str> = corpus.docs.iter().map(String::as_str).collect();
    let ctx = bertopic_core::TopicContext {
        docs: &docs,
        doc_topics: &corpus.doc_topics,
        topic_ids: &corpus.topic_ids,
        c_tf_idf: &corpus.c_tf_idf,
        vocabulary: &corpus.vocab,
        doc_weights: None,
        embedder: None,
        doc_embeddings: None,
    };
    let err = KeyBertInspired::default().refine(&ctx).unwrap_err();
    assert!(err.to_string().contains("embedding model"), "{err}");
}

#[test]
fn representative_docs_refuse_a_weighting_they_cannot_rebuild() {
    // Perturb one weight, as a different weighting (BM25, reduced frequent words, seed
    // words) would: the rebuilt per-document weights no longer reproduce the matrix.
    let corpus = Corpus::load();
    let c = &corpus.c_tf_idf;
    let mut values = c.values().to_vec();
    values[10] *= 1.5;
    let changed = bertopic_core::Csr::new(c.rows(), c.cols(), c.indptr().to_vec(), c.indices().to_vec(), values).unwrap();
    let docs: Vec<&str> = corpus.docs.iter().map(String::as_str).collect();
    let ctx = bertopic_core::TopicContext {
        docs: &docs,
        doc_topics: &corpus.doc_topics,
        topic_ids: &corpus.topic_ids,
        c_tf_idf: &changed,
        vocabulary: &corpus.vocab,
        doc_weights: None,
        embedder: Some(&corpus.lookup),
        doc_embeddings: None,
    };
    let err = representative_docs(&ctx, 500, 5).unwrap_err();
    assert!(err.to_string().contains("default class-based TF-IDF"), "{err}");
}

#[test]
fn main_words_have_the_top_scores_of_the_candidates() {
    // BERTopic's Main words are the top of the same c-TF-IDF ranking. Words tied at the
    // cut can change which word is picked, but not the multiset of scores, and the
    // scores are the c-TF-IDF values themselves.
    let corpus = Corpus::load();
    let main = topic_words_of(&corpus.pipeline["topic_words"]["Main"]);
    let index = corpus.word_index();
    let ours = corpus.with_ctx(false, |ctx| KeyBertInspired::default().candidate_words(ctx).unwrap());
    for (row, topic) in corpus.topic_ids.iter().enumerate() {
        let mut want: Vec<f64> = main[topic]
            .iter()
            .map(|(word, score)| {
                let value = corpus.c_tf_idf.get(row, index[word.as_str()]);
                assert!((f64::from(*score) - value).abs() < 1e-7, "topic {topic} {word}: {score} vs {value}");
                value
            })
            .collect();
        let mut got: Vec<f64> = ours[topic].iter().take(main[topic].len()).map(|w| corpus.c_tf_idf.get(row, index[w.as_str()])).collect();
        want.sort_by(|a, b| b.total_cmp(a));
        got.sort_by(|a, b| b.total_cmp(a));
        assert_eq!(got.len(), want.len(), "topic {topic}");
        for (g, w) in got.iter().zip(&want) {
            assert!((g - w).abs() <= 1e-12, "topic {topic}: score {g} vs {w}");
        }
    }
}

#[test]
fn mmr_words_match_pipeline() {
    let corpus = Corpus::load();
    let base = topic_words_of(&fixture("bertopic-represent/mmr.json")["base_words"]);
    let model = MaximalMarginalRelevance { diversity: 0.3, top_n_words: 10 };
    let got = corpus.with_ctx(false, |ctx| model.extract(ctx, &base).unwrap());
    assert_topic_words(&got, &corpus.pipeline["topic_words"]["MMR"], SCORE_TOL, "pipeline MMR");
}

#[test]
fn base_words_differ_from_bertopic_only_by_ties_at_the_cut() {
    // MMR's input is BERTopic's top 30 words per topic. Under the default tie rule the set
    // of 30 can differ from BERTopic's, and only by swapping words of equal c-TF-IDF score.
    let corpus = Corpus::load();
    let index = corpus.word_index();
    let base = topic_words_of(&fixture("bertopic-represent/mmr.json")["base_words"]);
    let ours = corpus.with_ctx(false, |ctx| KeyBertInspired::default().candidate_words(ctx).unwrap());
    let mut differing = Vec::new();
    for (row, topic) in corpus.topic_ids.iter().enumerate() {
        let theirs: BTreeSet<&str> = base[topic].iter().map(|(w, _)| w.as_str()).collect();
        let mine: BTreeSet<&str> = ours[topic].iter().take(30).map(String::as_str).collect();
        let score = |word: &str| corpus.c_tf_idf.get(row, index[word]);
        let mut only_bertopic: Vec<f64> = theirs.difference(&mine).map(|w| score(w)).collect();
        let mut only_ours: Vec<f64> = mine.difference(&theirs).map(|w| score(w)).collect();
        only_bertopic.sort_by(f64::total_cmp);
        only_ours.sort_by(f64::total_cmp);
        assert_eq!(only_bertopic, only_ours, "topic {topic}: base words differ beyond ties at the cut");
        if !only_bertopic.is_empty() {
            differing.push(*topic);
        }
    }
    assert_eq!(differing, vec![0, 2, 3, 4, 5], "topics whose base 30 differs under the default rule");
}

#[test]
fn keybert_words_differ_from_pipeline_only_where_documented() {
    // With the default tie rule, KeyBERT's top words change for topics -1, 0 and 1 only.
    let corpus = Corpus::load();
    let got = corpus.with_ctx(false, |ctx| KeyBertInspired::default().refine(ctx).unwrap());
    let want = topic_words_of(&corpus.pipeline["topic_words"]["KeyBERT"]);
    let differing: Vec<Topic> = got
        .iter()
        .filter(|(topic, words)| {
            let got_words: Vec<&str> = words.iter().map(|(w, _)| w.as_str()).collect();
            let want_words: Vec<&str> = want[topic].iter().map(|(w, _)| w.as_str()).collect();
            got_words != want_words
        })
        .map(|(&topic, _)| topic)
        .collect();
    assert_eq!(differing, vec![-1, 0, 1]);
}
