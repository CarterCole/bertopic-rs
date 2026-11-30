"""Tokenise the meanings corpus the way BERTopic's default CountVectorizer would with
English stop words removed, so the hlda crate can run on the same words without its
own copy of scikit-learn's tokeniser and stop-word list.

Run from the repository root:  .venv/bin/python pyref/hlda.py

Writes fixtures/hlda/meanings_tokens.json:
  docs      the 240 documents, en then para, in the order of fixtures/shared/
  topic     each document's topic index (into meanings.json's "topics")
  topics    the topic names
  tokens    each document's tokens, in order, from
            CountVectorizer(stop_words="english").build_analyzer()
  vocabulary  the sorted vocabulary CountVectorizer(stop_words="english") fits
"""

import json
import pathlib

from sklearn.feature_extraction.text import CountVectorizer

ROOT = pathlib.Path(__file__).resolve().parent.parent
SHARED = ROOT / "fixtures" / "shared"
OUT = ROOT / "fixtures" / "hlda"


def main():
    corpus = json.loads((SHARED / "meanings.json").read_text())
    docs = corpus["en"] + corpus["para"]
    topic = corpus["topic"] + corpus["topic"]
    cv = CountVectorizer(stop_words="english")
    analyze = cv.build_analyzer()
    tokens = [analyze(d) for d in docs]
    cv.fit(docs)
    vocabulary = sorted(cv.vocabulary_, key=cv.vocabulary_.get)
    OUT.mkdir(parents=True, exist_ok=True)
    out = {"docs": docs, "topic": topic, "topics": corpus["topics"], "tokens": tokens, "vocabulary": vocabulary}
    (OUT / "meanings_tokens.json").write_text(json.dumps(out, indent=0, ensure_ascii=False) + "\n")
    n = sum(len(t) for t in tokens)
    print(f"{len(docs)} docs, {n} tokens, {len(vocabulary)} words; {sum(not t for t in tokens)} empty docs")


if __name__ == "__main__":
    main()
