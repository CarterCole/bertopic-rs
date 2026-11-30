"""Reference values for the topic-coherence crate: gensim's topic coherence, topic
diversity as OCTIS defines it, and scikit-learn's NMI and adjusted Rand index.

Run from the repository root:  .venv/bin/python -P pyref/topic-coherence.py

Reads fixtures/shared/pipeline.json (240 docs and a BERTopic run's topic words and
topic assignments) and fixtures/shared/meanings.json (the corpus topics). Writes
fixtures/topic-coherence/eval.json, which holds everything the crate's parity tests
read, so they need no other fixture:

- docs: the 240 raw docs.
- texts: those docs tokenised with CountVectorizer().build_analyzer() (lowercase,
  token_pattern \\b\\w\\w+\\b), which the Rust crate's `tokenize` reproduces (checked by
  a test).
- pipeline: for each aspect in pipeline.json (Main, KeyBERT, MMR), the top 10 words of
  each topic except -1, and gensim's per-topic and aggregate coherence for u_mass,
  c_v, c_npmi and c_uci with gensim's default window sizes.
- diversity: OCTIS's topic diversity on those top-10 words.
- labels: the corpus topics ("true") and the BERTopic run's topics ("pred", with the
  outlier topic -1) for the 240 docs.
- agreement: NMI (arithmetic average) and ARI of those labelings, with the outlier
  topic -1 kept as a label and with it dropped.
- synthetic: a small hand-written corpus that exercises the parts of gensim's
  pipeline the 240 docs do not: window sliding with repeated words, empty and short
  documents, topic words missing from the texts, and the topn truncation rule.
- agreement_cases: small label pairs for NMI and ARI, including single-cluster and
  outlier cases.
"""

import json
import logging
import math
import pathlib
import warnings

import gensim
import sklearn
from gensim.corpora import Dictionary
from gensim.models.coherencemodel import CoherenceModel
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

warnings.filterwarnings("ignore")
logging.getLogger("gensim").setLevel(logging.ERROR)

ROOT = pathlib.Path(__file__).resolve().parent.parent
SHARED = ROOT / "fixtures" / "shared"
OUT = ROOT / "fixtures" / "topic-coherence"
MEASURES = ["u_mass", "c_v", "c_npmi", "c_uci"]
ASPECTS = ["Main", "KeyBERT", "MMR"]
TOPN = 10
TOPK = 10

analyzer = CountVectorizer().build_analyzer()


def num(x):
    """A float for JSON, with NaN as null (JSON has no NaN)."""
    x = float(x)
    return None if math.isnan(x) else x


def coherence(topics, texts, dictionary, measure, window_size=None, topn=TOPN):
    """gensim's per-topic values and aggregate for one measure."""
    kwargs = dict(topics=topics, texts=texts, dictionary=dictionary, coherence=measure, topn=topn)
    if window_size is not None:
        kwargs["window_size"] = window_size
    cm = CoherenceModel(**kwargs)
    return {
        "window_size": cm.window_size,
        "per_topic": [num(x) for x in cm.get_coherence_per_topic()],
        "coherence": num(cm.get_coherence()),
    }


def diversity(topics, k):
    """OCTIS's TopicDiversity: unique words among each topic's first k, over k * topics."""
    unique = set()
    for t in topics:
        unique |= set(t[:k])
    return len(unique) / (k * len(topics))


def agreement(true, pred):
    return {"nmi": num(normalized_mutual_info_score(true, pred)), "ari": num(adjusted_rand_score(true, pred))}


def main():
    p = json.loads((SHARED / "pipeline.json").read_text())
    meanings = json.loads((SHARED / "meanings.json").read_text())
    docs = p["docs"]
    assert docs == meanings["en"] + meanings["para"]
    texts = [analyzer(d) for d in docs]
    dictionary = Dictionary(texts)
    topic_ids = [t for t in p["topic_ids"] if t != -1]

    pipeline = {}
    for aspect in ASPECTS:
        words = p["topic_words"][aspect]
        topics = [[w for w, _ in words[str(t)]][:TOPN] for t in topic_ids]
        assert all(len(t) == TOPN for t in topics), aspect
        pipeline[aspect] = {
            "topic_ids": topic_ids,
            "topics": topics,
            "coherence": {m: coherence(topics, texts, dictionary, m) for m in MEASURES},
            "diversity": {"k": TOPK, "value": num(diversity(topics, TOPK))},
        }

    # Corpus topics: the 120 en sentences and their 120 para paraphrases share a topic.
    assert len(meanings["topic"]) * 2 == len(docs)
    true_labels = meanings["topic"] + meanings["topic"]
    pred = p["topics"]
    keep = [i for i, t in enumerate(pred) if t != -1]
    agree = {
        "all_docs": agreement(true_labels, pred),
        "without_outliers": agreement([true_labels[i] for i in keep], [pred[i] for i in keep]),
    }

    # Synthetic corpus for the cases the 240 docs do not reach.
    syn_docs = [
        "red apple red fruit red apple sweet fruit grows on trees",
        "the dog chased the ball across the green park",
        "apple and banana are fruit and fruit is sweet",
        "",
        "dog ball",
        "green apple green park green tree tree apple red",
        "a bb ccc",
    ]
    syn_texts = [analyzer(d) for d in syn_docs]
    syn_dictionary = Dictionary(syn_texts)
    # "zebra" is in no text, so gensim drops it; the third topic has one unknown word.
    syn_topics = [
        ["red", "apple", "fruit", "sweet", "zebra"],
        ["dog", "ball", "park", "green", "tree", "apple", "red", "fruit"],
        ["ball", "park", "tree", "xylophone", "dog", "red", "apple", "green", "fruit", "sweet"],
    ]
    cases = []
    for m in MEASURES:
        # Default window (110 for c_v, 10 for c_uci/c_npmi, none for u_mass), topn 3:
        # every topic is cut to 3 words.
        cases.append({"measure": m, "window_size": None, "topn": 3,
                      **coherence(syn_topics, syn_texts, syn_dictionary, m, None, 3)})
        # Explicit small window, so every sliding-window measure slides on these
        # documents; topn 6 is longer than the first topic (4 known words), so gensim
        # truncates nothing and the other topics keep their full length.
        w = 5 if m == "c_v" else 3
        cases.append({"measure": m, "window_size": w, "topn": 6,
                      **coherence(syn_topics, syn_texts, syn_dictionary, m, w, 6)})

    agreement_cases = []
    for true, pred_c in [
        ([0, 0, 1, 1], [0, 1, 0, 1]),
        ([0, 0, 0, 0], [0, 0, 0, 0]),
        ([0, 0, 0], [1, 2, 3]),
        ([0, 1, 2, -1, -1, 2, 1], [3, 3, 4, 5, 4, 5, 3]),
        ([0, 0, 1, 1, 2, 2, 2], [0, 0, 0, 1, 1, 2, 2]),
        ([0, 1], [0, 0]),
    ]:
        agreement_cases.append({"true": true, "pred": pred_c, **agreement(true, pred_c)})

    out = {
        "sources": {"gensim": gensim.__version__, "scikit-learn": sklearn.__version__,
                    "tokenizer": "sklearn CountVectorizer().build_analyzer()"},
        "measures": MEASURES,
        "docs": docs,
        "texts": texts,
        "pipeline": pipeline,
        "labels": {"true": true_labels, "pred": pred},
        "agreement": agree,
        "synthetic": {"texts": syn_texts, "topics": syn_topics, "cases": cases},
        "agreement_cases": agreement_cases,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "eval.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    for aspect in ASPECTS:
        c = pipeline[aspect]["coherence"]
        print(aspect, {m: round(c[m]["coherence"], 6) for m in MEASURES}, "diversity", pipeline[aspect]["diversity"]["value"])
    print("agreement", agree)


if __name__ == "__main__":
    main()
