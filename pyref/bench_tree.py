"""Score topic trees on 20 Newsgroups against the newsgroups and their families.

    .venv/bin/python -I pyref/bench_tree.py [DERIVED]

Reads docs.json and, under runs/, every BERTopic run that has a `hierarchy`
(python_seedN.json, rust_seedN.json) and every hLDA run (hlda*_seedN.json). Writes
tree_results.md beside them.

The newsgroups form a hierarchy of their own: 20 groups in 6 families (computers:
comp.*; recreation: rec.*; science: sci.*; politics: talk.politics.*; religion:
alt.atheism, soc.religion.christian, talk.religion.misc; for sale: misc.forsale).

- Dendrogram purity (Heller & Ghahramani 2005): over pairs of documents with the same
  label, the share of the documents under their lowest common ancestor that carry that
  label; 1 when every label sits in its own subtree. Sampled over 50,000 pairs, and
  compared with the same tree with documents shuffled among its leaves (chance).
- Cuts: BERTopic's tree cut into 6 and into 20 clusters (merging topics in order of
  distance), hLDA's branches (level 1) and leaves; NMI against families and groups.
BERTopic's trees cover the documents that got a topic (its outliers sit outside the
tree); hLDA's cover its sample. The `on hLDA sample` rows score BERTopic on the sampled
documents only, for a like-for-like comparison.
"""

import json
import pathlib
import random
import sys
from collections import Counter, defaultdict

from sklearn.metrics import normalized_mutual_info_score

DEFAULT = pathlib.Path("/Users/carter/Code/ai/corpora/20newsgroups/derived")


def family(name):
    if name.startswith("comp."):
        return "computers"
    if name.startswith("rec."):
        return "recreation"
    if name.startswith("sci."):
        return "science"
    if name.startswith("talk.politics"):
        return "politics"
    if name in ("alt.atheism", "soc.religion.christian", "talk.religion.misc"):
        return "religion"
    if name == "misc.forsale":
        return "for sale"
    raise ValueError(f"no family for {name}")


class Tree:
    """Nodes with parents; documents at leaves."""

    def __init__(self, parent, doc_leaf):
        self.parent = parent  # node -> parent (root -> None)
        self.doc_leaf = doc_leaf  # doc -> leaf node
        self.depth = {}
        for node in parent:
            self._depth(node)

    def _depth(self, node):
        if node in self.depth:
            return self.depth[node]
        p = self.parent[node]
        self.depth[node] = 0 if p is None else self._depth(p) + 1
        return self.depth[node]

    def lca(self, a, b):
        while self.depth[a] > self.depth[b]:
            a = self.parent[a]
        while self.depth[b] > self.depth[a]:
            b = self.parent[b]
        while a != b:
            a, b = self.parent[a], self.parent[b]
        return a

    def purity(self, labels, pairs):
        counts = defaultdict(Counter)
        for doc, leaf in self.doc_leaf.items():
            node = leaf
            while node is not None:
                counts[node][labels[doc]] += 1
                node = self.parent[node]
        total = {n: sum(c.values()) for n, c in counts.items()}
        s = 0.0
        for a, b in pairs:
            node = self.lca(self.doc_leaf[a], self.doc_leaf[b])
            s += counts[node][labels[a]] / total[node]
        return s / len(pairs)


def same_label_pairs(docs, labels, n, rng):
    by = defaultdict(list)
    for d in docs:
        by[labels[d]].append(d)
    groups = [g for g in by.values() if len(g) > 1]
    weights = [len(g) * (len(g) - 1) / 2 for g in groups]
    pairs = []
    for g in rng.choices(groups, weights=weights, k=n):
        pairs.append(tuple(rng.sample(g, 2)))
    return pairs


def dendrogram_purity(tree, labels, rng, n_pairs=50_000, shuffles=3):
    docs = list(tree.doc_leaf)
    pairs = same_label_pairs(docs, labels, n_pairs, rng)
    real = tree.purity(labels, pairs)
    chance = []
    for _ in range(shuffles):
        perm = docs[:]
        rng.shuffle(perm)
        shuffled = dict(zip(docs, (labels[d] for d in perm)))
        chance.append(tree.purity(shuffled, same_label_pairs(docs, shuffled, n_pairs, rng)))
    return real, sum(chance) / len(chance)


def bertopic_tree(run, keep=None):
    topics = run["topics"]
    hier = run["hierarchy"]
    parent = {}
    for row in hier:
        parent[row["child_left_id"]] = row["parent_id"]
        parent[row["child_right_id"]] = row["parent_id"]
        parent.setdefault(row["parent_id"], None)
    for row in hier:
        parent.setdefault(row["parent_id"], None)
    ids = {int(t) for t in run["topic_words"]} - {-1}
    for t in ids:
        parent.setdefault(t, None)
    doc_leaf = {d: t for d, t in enumerate(topics) if t != -1 and (keep is None or d in keep)}
    return Tree(parent, doc_leaf)


def bertopic_cut(run, k):
    """Topic -> cluster after merging topics in order of distance until k remain."""
    ids = sorted({int(t) for t in run["topic_words"]} - {-1})
    root = {t: t for t in ids}

    def find(x):
        while root.get(x, x) != x:
            x = root[x]
        return x

    clusters = len(ids)
    for row in sorted(run["hierarchy"], key=lambda r: r["distance"]):
        if clusters <= k:
            break
        a, b = find(row["child_left_id"]), find(row["child_right_id"])
        p = row["parent_id"]
        root[a] = p
        root[b] = p
        root[p] = p
        clusters -= 1
    return {t: find(t) for t in ids}


def hlda_tree(run):
    parent = {n["id"]: n["parent"] for n in run["nodes"]}
    doc_leaf = {d: path[-1] for d, path in zip(run["doc_index"], run["paths"])}
    return Tree(parent, doc_leaf)


def main():
    derived = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT
    d = json.loads((derived / "docs.json").read_text())
    names = d["label_names"]
    groups = d["labels"]
    fams = [family(names[g]) for g in groups]
    runs = derived / "runs"
    bert = [p for p in sorted(runs.glob("*_seed*.json")) if not p.name.startswith("hlda") and "reduced" not in p.name]
    bert = [(p, json.loads(p.read_text())) for p in bert]
    bert = [(p, r) for p, r in bert if "hierarchy" in r]
    hlda = [(p, json.loads(p.read_text())) for p in sorted(runs.glob("hlda*_seed*.json"))]
    sample = set(hlda[0][1]["doc_index"]) if hlda else None

    lines = [
        "| tree | documents | nodes | purity, 20 groups (chance) | purity, 6 families (chance) | NMI families, 6-way cut | NMI groups, 20-way cut |",
        "|---|---|---|---|---|---|---|",
    ]
    rng = random.Random(0)

    def row(name, tree, cut_fam, cut_grp, n_nodes):
        docs = list(tree.doc_leaf)
        g, gc = dendrogram_purity(tree, groups, rng)
        f, fc = dendrogram_purity(tree, fams, rng)
        nf = normalized_mutual_info_score([fams[x] for x in docs], [cut_fam[x] for x in docs])
        ng = normalized_mutual_info_score([groups[x] for x in docs], [cut_grp[x] for x in docs])
        lines.append(f"| {name} | {len(docs)} | {n_nodes} | {g:.3f} ({gc:.3f}) | {f:.3f} ({fc:.3f}) | {nf:.3f} | {ng:.3f} |")
        print(lines[-1], flush=True)

    for p, r in bert:
        label = f"BERTopic {r['impl']}, seed {r['seed']}"
        c6, c20 = bertopic_cut(r, 6), bertopic_cut(r, 20)
        topics = r["topics"]
        n_nodes = len({int(t) for t in r["topic_words"]} - {-1}) + len(r["hierarchy"])
        for keep, suffix in [(None, ""), (sample, " on hLDA sample")]:
            if keep is None or sample:
                tree = bertopic_tree(r, keep)
                docs = list(tree.doc_leaf)
                row(label + suffix, tree, {x: c6[topics[x]] for x in docs}, {x: c20[topics[x]] for x in docs}, n_nodes)
    for p, r in hlda:
        tree = hlda_tree(r)
        branch = {x: path[1] for x, path in zip(r["doc_index"], r["paths"])}
        leaf = {x: path[-1] for x, path in zip(r["doc_index"], r["paths"])}
        n_b = len(set(branch.values()))
        n_l = len(set(leaf.values()))
        row(f"{r['impl']} (cuts: {n_b} branches, {n_l} leaves), seed {r['seed']}", tree, branch, leaf, len(r["nodes"]))

    # The top of each tree: BERTopic's 6-way cut, hLDA's largest branches.
    out = ["", "### What the top of each tree holds", ""]
    for p, r in bert[:2]:
        c6 = bertopic_cut(r, 6)
        topics = r["topics"]
        names_by_id = {row["parent_id"]: row["parent_name"] for row in r["hierarchy"]}
        clusters = defaultdict(list)
        for x, t in enumerate(topics):
            if t != -1:
                clusters[c6[t]].append(x)
        out.append(f"BERTopic {r['impl']}, seed {r['seed']}, cut into 6:")
        for c, docs in sorted(clusters.items(), key=lambda kv: -len(kv[1])):
            mix = Counter(fams[x] for x in docs).most_common(3)
            mix_s = ", ".join(f"{k} {v / len(docs):.0%}" for k, v in mix)
            nm = names_by_id.get(c) or "_".join(r["topic_words"][str(c)][:5])
            out.append(f"- {len(docs)} docs ({mix_s}): {nm}")
        out.append("")
    for p, r in hlda:
        out.append(f"{r['impl']}, seed {r['seed']}: branches holding at least 2% of documents:")
        by_branch = defaultdict(list)
        for x, path in zip(r["doc_index"], r["paths"]):
            by_branch[path[1]].append(x)
        words = {n["id"]: n["top_words"] for n in r["nodes"]}
        root_words = words[r["paths"][0][0]]
        out.append(f"- root: {' '.join(root_words[:8])}")
        n = len(r["doc_index"])
        for b, docs in sorted(by_branch.items(), key=lambda kv: -len(kv[1])):
            if len(docs) < 0.02 * n:
                continue
            mix = Counter(fams[x] for x in docs).most_common(3)
            mix_s = ", ".join(f"{k} {v / len(docs):.0%}" for k, v in mix)
            out.append(f"- {len(docs)} docs ({mix_s}): {' '.join(words[b][:8])}")
        out.append("")
    text = "\n".join(lines + out)
    (derived / "tree_results.md").write_text(text + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
