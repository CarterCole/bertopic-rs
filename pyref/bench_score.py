"""Score the 20 Newsgroups benchmark runs (Python and Rust) the same way.

    .venv/bin/python -I pyref/bench_score.py [DERIVED]

DERIVED defaults to /Users/carter/Code/ai/corpora/20newsgroups/derived. Reads
docs.json and every runs/*_seedN.json, and writes results.json and results.md there.

Per run:
- topics found (not counting -1) and the share of documents left as outliers;
- NPMI coherence (gensim c_npmi, top 10 words, sliding window 10) over the documents,
  tokenised as BERTopic counts them (its English preprocessing, then
  CountVectorizer(stop_words="english")'s analyzer); topic words the texts don't hold
  are dropped, as gensim does;
- topic diversity: distinct words among the topics' top 10, over 10 x topics;
- NMI and ARI against the 20 newsgroup labels, over all documents (outliers as one
  cluster) and over the documents that got a topic;
- fit time, from the run.
"""

import json
import pathlib
import re
import statistics
import sys

from gensim.corpora import Dictionary
from gensim.models.coherencemodel import CoherenceModel
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

DEFAULT = pathlib.Path("/Users/carter/Code/ai/corpora/20newsgroups/derived")


def preprocess(doc):
    doc = doc.replace("\n", " ").replace("\t", " ")
    doc = re.sub(r"[^A-Za-z0-9 ]+", "", doc)
    return doc if doc != "" else "emptydoc"


def score(run, texts, dictionary, labels):
    topics = run["topics"]
    ids = sorted({int(t) for t in run["topic_words"]} - {-1})
    words = [[w for w in run["topic_words"][str(t)] if w in dictionary.token2id] for t in ids]
    words = [w for w in words if len(w) >= 2]
    npmi = CoherenceModel(topics=words, texts=texts, dictionary=dictionary, coherence="c_npmi", topn=10).get_coherence()
    top = [run["topic_words"][str(t)][:10] for t in ids]
    diversity = len({w for ws in top for w in ws}) / (10 * len(top)) if top else 0.0
    kept = [i for i, t in enumerate(topics) if t != -1]
    return {
        "impl": run["impl"],
        "seed": run["seed"],
        "topics": len(ids),
        "outliers": sum(t == -1 for t in topics) / len(topics),
        "npmi": npmi,
        "diversity": diversity,
        "nmi": normalized_mutual_info_score(labels, topics),
        "ari": adjusted_rand_score(labels, topics),
        "nmi_assigned": normalized_mutual_info_score([labels[i] for i in kept], [topics[i] for i in kept]),
        "fit_seconds": run["fit_seconds"],
    }


def main():
    derived = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT
    d = json.loads((derived / "docs.json").read_text())
    analyzer = CountVectorizer(stop_words="english").build_analyzer()
    texts = [analyzer(preprocess(doc)) for doc in d["docs"]]
    dictionary = Dictionary(texts)
    rows = []
    for path in sorted((derived / "runs").glob("*_seed*.json")):
        if "reduced" in path.name or path.name.startswith("hlda"):
            continue
        run = json.loads(path.read_text())
        rows.append(score(run, texts, dictionary, d["labels"]))
        r = rows[-1]
        print(f"{path.name}: {r['topics']} topics, NPMI {r['npmi']:.3f}, NMI {r['nmi']:.3f}", flush=True)
    (derived / "results.json").write_text(json.dumps(rows, indent=1))

    cols = [
        ("topics", "topics", "{:.0f}"),
        ("outliers", "outliers", "{:.0%}"),
        ("npmi", "NPMI", "{:.3f}"),
        ("diversity", "diversity", "{:.2f}"),
        ("nmi", "NMI", "{:.3f}"),
        ("ari", "ARI", "{:.3f}"),
        ("nmi_assigned", "NMI (assigned)", "{:.3f}"),
        ("fit_seconds", "fit (s)", "{:.1f}"),
    ]
    impls = []
    for r in rows:
        if r["impl"] not in impls:
            impls.append(r["impl"])
    lines = [
        f"20 Newsgroups, {len(d['docs'])} documents, {len(d['label_names'])} labels; "
        "mean ± sd over seeds (n per row in brackets)",
        "",
        "| run | " + " | ".join(c[1] for c in cols) + " |",
        "|---|" + "---|" * len(cols),
    ]
    for impl in impls:
        group = [r for r in rows if r["impl"] == impl]
        cells = []
        for key, _, fmt in cols:
            vals = [r[key] for r in group]
            m = statistics.mean(vals)
            sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
            cells.append(fmt.format(m) + (" ± " + fmt.format(sd) if len(vals) > 1 else ""))
        lines.append(f"| {impl} ({len(group)}) | " + " | ".join(cells) + " |")
    table = "\n".join(lines)
    (derived / "results.md").write_text(table + "\n")
    print()
    print(table)


if __name__ == "__main__":
    main()
