//! Consensus topics: the topics that recur across several fits, each defined by its
//! stable core of documents and identified by a content address.
//!
//! A single BERTopic fit depends on its seeds. On 20 Newsgroups, three seeds group the
//! posts they all assign almost identically (adjusted Rand index 0.97), but only 56 to 75%
//! of the topics recur, the topic numbers are arbitrary, and a quarter of the posts are
//! outliers in some runs and not others. A topic that should keep one identity (to be
//! referenced, stored, or compared over time) therefore needs a definition that doesn't
//! depend on one run.
//!
//! [`consensus_topics`] takes the document topics of several runs over the same
//! documents (for example the same pipeline with different seeds) and:
//! 1. links topics of different runs that are each other's best match by shared
//!    documents, with Jaccard similarity at least [`ConsensusParams::min_jaccard`];
//! 2. keeps the groups of linked topics found in at least
//!    [`ConsensusParams::min_recurrence`] of the runs;
//! 3. gives each its graded **membership** (each document's share of the runs that put
//!    it in the topic: a probability over runs) and its **core**, that membership cut at
//!    [`ConsensusParams::core_share`] (cores are disjoint while `core_share` is above
//!    0.5). On 20 Newsgroups the shares are strongly two-humped: with five runs, 30-35%
//!    of posts are in their topic in all five, 39-50% in none, and 15-26% in between,
//!    so the cut decides only the borderline documents;
//! 4. identifies it by a **content address**: the SHA-256 of a recipe string (what was
//!    fitted, and how) and the sorted SHA-256 hashes of the core documents' text.
//!
//! The address names one exact definition. Another batch of runs gives cores that
//! overlap but rarely coincide, so its addresses differ; [`match_consensus`] links two
//! sets of consensus topics by core overlap, which is how a definition is related to
//! its successor. Leave the seeds out of the recipe, so that equal cores from different
//! batches get equal addresses.
//!
//! [`describe`] adds words (class-based TF-IDF over the cores, as BERTopic computes
//! topic words) and, given embeddings, each core's mean direction and its **anchors**:
//! the core documents closest to that direction, with their own content address
//! ([`ConsensusTopic::anchor_id`]). Words and centroid are not part of either identity.
//!
//! How stable these are, on 20 Newsgroups (two independent batches of five seeds each,
//! about 76 consensus topics from a hub of three language models, 170 from
//! all-MiniLM-L6-v2): 84-85% of one batch's topics have a match in the other with core
//! Jaccard at least 0.5, holding 95-96% of the core documents, and matched centroids
//! agree at cosine 0.99-0.998. Whole-core addresses coincide for only about a fifth of
//! the matched topics, because a few borderline documents flip in or out; addresses of
//! the 3-5 most central documents coincide for 61-67%. So an address names one version
//! of a topic, and versions are related by core overlap and centroid cosine
//! ([`match_consensus`]), not by address equality alone.

use std::collections::HashMap;

use sha2::{Digest, Sha256};

use crate::text::{preprocess, top_words};
use crate::{Error, Matrix, OUTLIER, Result, Topic, Vectorizer, Weighting};

/// How strict the consensus is.
#[derive(Clone, Debug, PartialEq)]
pub struct ConsensusParams {
    /// Least Jaccard similarity of two runs' document sets for their topics to be linked
    /// (default 0.5).
    pub min_jaccard: f64,
    /// Least share of the runs a consensus topic must be found in (default 0.8).
    pub min_recurrence: f64,
    /// Least share of all the runs in which a document must be in the topic to be in its
    /// core (default 0.8).
    pub core_share: f64,
}

impl Default for ConsensusParams {
    fn default() -> Self {
        ConsensusParams { min_jaccard: 0.5, min_recurrence: 0.8, core_share: 0.8 }
    }
}

/// A topic that recurs across runs.
#[derive(Clone, Debug, PartialEq)]
pub struct ConsensusTopic {
    /// Content address: lowercase hex SHA-256 of the recipe and the sorted hashes of the
    /// core documents (see [`consensus_topics`]).
    pub id: String,
    /// The core documents, as ascending indices into the documents given: those whose
    /// `membership` is at least [`ConsensusParams::core_share`].
    pub core: Vec<usize>,
    /// Every document any run put in this topic, with the share of all the runs that did,
    /// ascending by index: the graded membership the core cuts.
    pub membership: Vec<(usize, f64)>,
    /// Share of the runs in which the topic was found.
    pub recurrence: f64,
    /// The topic it was found as in each run (the largest one, if a run split it), or
    /// `None` where it wasn't found.
    pub matched: Vec<Option<Topic>>,
    /// Words from class-based TF-IDF over the cores, best first; empty until
    /// [`describe`].
    pub words: Vec<(String, f32)>,
    /// The core's mean embedding, scaled to unit length; `None` until [`describe`] is
    /// given embeddings.
    pub centroid: Option<Vec<f32>>,
    /// The core documents closest to the centroid by cosine, closest first (ties by
    /// index); empty until [`describe`] is given embeddings.
    pub anchors: Vec<usize>,
    /// Content address of the anchors (the recipe and the anchors' text), steadier
    /// across batches than `id`; `None` until [`describe`] is given embeddings.
    pub anchor_id: Option<String>,
}

/// Lowercase hex SHA-256 of a document's text, as used in the content address.
pub fn document_hash(doc: &str) -> String {
    hex(&Sha256::digest(doc.as_bytes()))
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// The content address of a core: SHA-256 over a version tag, the recipe, and the
/// sorted hashes of the core documents, one per line.
pub fn consensus_id(recipe: &str, core_docs: &[&str]) -> String {
    let mut hashes: Vec<String> = core_docs.iter().map(|d| document_hash(d)).collect();
    hashes.sort_unstable();
    hashes.dedup();
    let mut h = Sha256::new();
    h.update(b"bertopic-rs consensus topic v1\n");
    h.update(b"recipe ");
    h.update(recipe.as_bytes());
    h.update(b"\n");
    for d in &hashes {
        h.update(d.as_bytes());
        h.update(b"\n");
    }
    hex(&h.finalize())
}

struct UnionFind(Vec<usize>);

impl UnionFind {
    fn find(&mut self, x: usize) -> usize {
        let mut r = x;
        while self.0[r] != r {
            r = self.0[r];
        }
        let mut x = x;
        while self.0[x] != r {
            let next = self.0[x];
            self.0[x] = r;
            x = next;
        }
        r
    }

    fn union(&mut self, a: usize, b: usize) {
        let (a, b) = (self.find(a), self.find(b));
        if a != b {
            self.0[a.max(b)] = a.min(b);
        }
    }
}

/// Consensus topics of several runs' document topics (each `runs[r][i]` is document
/// i's topic in run r, `OUTLIER` for none) over the same `docs`. See the module docs.
pub fn consensus_topics(runs: &[Vec<Topic>], docs: &[&str], recipe: &str, params: &ConsensusParams) -> Result<Vec<ConsensusTopic>> {
    if runs.len() < 2 {
        return Err(Error::Param("a consensus needs at least two runs".into()));
    }
    let n = docs.len();
    if let Some(r) = runs.iter().position(|run| run.len() != n) {
        return Err(Error::Shape(format!("run {r} has {} topics for {n} documents", runs[r].len())));
    }
    for (name, v) in [("min_jaccard", params.min_jaccard), ("min_recurrence", params.min_recurrence), ("core_share", params.core_share)] {
        if !(0.0..=1.0).contains(&v) || v == 0.0 {
            return Err(Error::Param(format!("{name} must be in (0, 1], not {v}")));
        }
    }

    // Nodes: (run, topic); sizes of their document sets.
    let mut node_of: HashMap<(usize, Topic), usize> = HashMap::new();
    let mut nodes: Vec<(usize, Topic)> = Vec::new();
    let mut size: Vec<usize> = Vec::new();
    for (r, run) in runs.iter().enumerate() {
        for &t in run.iter().filter(|&&t| t != OUTLIER) {
            let id = *node_of.entry((r, t)).or_insert_with(|| {
                nodes.push((r, t));
                size.push(0);
                nodes.len() - 1
            });
            size[id] += 1;
        }
    }

    // Link mutual best matches between every pair of runs.
    let mut uf = UnionFind((0..nodes.len()).collect());
    for a in 0..runs.len() {
        for b in a + 1..runs.len() {
            let mut shared: HashMap<(usize, usize), usize> = HashMap::new();
            for i in 0..n {
                let (ta, tb) = (runs[a][i], runs[b][i]);
                if ta != OUTLIER && tb != OUTLIER {
                    *shared.entry((node_of[&(a, ta)], node_of[&(b, tb)])).or_insert(0) += 1;
                }
            }
            let mut best_a: HashMap<usize, (f64, usize)> = HashMap::new();
            let mut best_b: HashMap<usize, (f64, usize)> = HashMap::new();
            for (&(x, y), &s) in &shared {
                let j = s as f64 / (size[x] + size[y] - s) as f64;
                // Ties go to the lower node id, so the result doesn't depend on hash order.
                let better = |cur: Option<&(f64, usize)>, other: usize| cur.is_none_or(|&(bj, bo)| j > bj || (j == bj && other < bo));
                if better(best_a.get(&x), y) {
                    best_a.insert(x, (j, y));
                }
                if better(best_b.get(&y), x) {
                    best_b.insert(y, (j, x));
                }
            }
            for (&x, &(j, y)) in &best_a {
                if j >= params.min_jaccard && best_b.get(&y).is_some_and(|&(_, bx)| bx == x) {
                    uf.union(x, y);
                }
            }
        }
    }

    // Groups of linked topics.
    let mut groups: HashMap<usize, Vec<usize>> = HashMap::new();
    for id in 0..nodes.len() {
        groups.entry(uf.find(id)).or_default().push(id);
    }
    let r_total = runs.len() as f64;
    let need_core = params.core_share * r_total - 1e-9;
    let mut out = Vec::new();
    for members in groups.values() {
        let mut matched: Vec<Option<(Topic, usize)>> = vec![None; runs.len()];
        for &id in members {
            let (r, t) = nodes[id];
            if matched[r].is_none_or(|(_, s)| size[id] > s) {
                matched[r] = Some((t, size[id]));
            }
        }
        let present = matched.iter().filter(|m| m.is_some()).count();
        let recurrence = present as f64 / r_total;
        if recurrence + 1e-9 < params.min_recurrence {
            continue;
        }
        let in_group: Vec<Vec<Topic>> = (0..runs.len())
            .map(|r| members.iter().filter(|&&id| nodes[id].0 == r).map(|&id| nodes[id].1).collect())
            .collect();
        let membership: Vec<(usize, f64)> = (0..n)
            .filter_map(|i| {
                let k = (0..runs.len()).filter(|&r| in_group[r].contains(&runs[r][i])).count();
                (k > 0).then(|| (i, k as f64 / r_total))
            })
            .collect();
        let core: Vec<usize> = membership.iter().filter(|(_, sh)| sh * r_total >= need_core).map(|&(i, _)| i).collect();
        if core.is_empty() {
            continue;
        }
        let core_docs: Vec<&str> = core.iter().map(|&i| docs[i]).collect();
        out.push(ConsensusTopic {
            id: consensus_id(recipe, &core_docs),
            core,
            membership,
            recurrence,
            matched: matched.into_iter().map(|m| m.map(|(t, _)| t)).collect(),
            words: Vec::new(),
            centroid: None,
            anchors: Vec::new(),
            anchor_id: None,
        });
    }
    out.sort_by(|a, b| b.core.len().cmp(&a.core.len()).then_with(|| a.id.cmp(&b.id)));
    Ok(out)
}

/// What [`describe`] adds besides words.
#[derive(Clone, Debug, PartialEq)]
pub struct DescribeOptions<'a> {
    /// Words kept per topic (BERTopic's `top_n_words`, default 10).
    pub top_n: usize,
    /// Apply BERTopic's English preprocessing to the text first (default true).
    pub english: bool,
    /// One row per document; gives each topic its centroid and anchors.
    pub embeddings: Option<&'a Matrix>,
    /// Anchors per topic (default 5).
    pub anchor_k: usize,
    /// The recipe for the anchors' content address (use the one given to
    /// [`consensus_topics`]).
    pub recipe: &'a str,
}

impl Default for DescribeOptions<'_> {
    fn default() -> Self {
        DescribeOptions { top_n: 10, english: true, embeddings: None, anchor_k: 5, recipe: "" }
    }
}

/// Fill each topic's words (class-based TF-IDF over the cores, with every document
/// outside a core as the outlier class, as BERTopic counts topics) and, with
/// embeddings, its unit-length mean direction and its anchors.
pub fn describe(
    topics: &mut [ConsensusTopic],
    docs: &[&str],
    vectorizer: &mut dyn Vectorizer,
    weighting: &mut dyn Weighting,
    opts: &DescribeOptions<'_>,
) -> Result<()> {
    let (top_n, english, embeddings) = (opts.top_n, opts.english, opts.embeddings);
    let mut label: Vec<Option<usize>> = vec![None; docs.len()];
    for (k, t) in topics.iter().enumerate() {
        for &i in &t.core {
            if i >= docs.len() {
                return Err(Error::Shape(format!("core document {i} of {} documents", docs.len())));
            }
            label[i].get_or_insert(k);
        }
    }
    // Rows: the outlier class first (as BERTopic orders topic -1), then each topic.
    let mut joined = vec![String::new(); topics.len() + 1];
    for (i, doc) in docs.iter().enumerate() {
        let row = label[i].map_or(0, |k| k + 1);
        if !joined[row].is_empty() {
            joined[row].push(' ');
        }
        joined[row].push_str(&preprocess(doc, english));
    }
    let refs: Vec<&str> = joined.iter().map(String::as_str).collect();
    let counts = vectorizer.fit_transform(&refs)?;
    let c = weighting.fit_transform(&counts)?;
    let words = top_words(&c, vectorizer.vocabulary(), top_n);
    for (t, w) in topics.iter_mut().zip(words.into_iter().skip(1)) {
        t.words = w;
    }
    if let Some(e) = embeddings {
        if e.rows() != docs.len() {
            return Err(Error::Shape(format!("{} embeddings for {} documents", e.rows(), docs.len())));
        }
        for t in topics.iter_mut() {
            let mut m = vec![0f64; e.cols()];
            for &i in &t.core {
                m.iter_mut().zip(e.row(i)).for_each(|(a, &b)| *a += f64::from(b));
            }
            let norm = m.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-12);
            let centroid: Vec<f64> = m.into_iter().map(|v| v / norm).collect();
            let mut by_closeness: Vec<(f64, usize)> = t
                .core
                .iter()
                .map(|&i| {
                    let row = e.row(i);
                    let len = row.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>().sqrt().max(1e-12);
                    (row.iter().zip(&centroid).map(|(&v, c)| f64::from(v) * c).sum::<f64>() / len, i)
                })
                .collect();
            by_closeness.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            t.anchors = by_closeness.into_iter().take(opts.anchor_k).map(|(_, i)| i).collect();
            let anchor_docs: Vec<&str> = t.anchors.iter().map(|&i| docs[i]).collect();
            t.anchor_id = Some(consensus_id(opts.recipe, &anchor_docs));
            t.centroid = Some(centroid.into_iter().map(|v| v as f32).collect());
        }
    }
    Ok(())
}

/// For each topic of `a`, its best match in `b` by core overlap (Jaccard over core
/// documents): `(index in b, Jaccard)`, or `None` when no core in `b` shares a document.
/// Use it to relate two batches' consensus topics, or a definition to its successor.
pub fn match_consensus(a: &[ConsensusTopic], b: &[ConsensusTopic]) -> Vec<Option<(usize, f64)>> {
    let mut owner: HashMap<usize, usize> = HashMap::new();
    for (k, t) in b.iter().enumerate() {
        for &i in &t.core {
            owner.entry(i).or_insert(k);
        }
    }
    a.iter()
        .map(|t| {
            let mut shared: HashMap<usize, usize> = HashMap::new();
            for i in &t.core {
                if let Some(&k) = owner.get(i) {
                    *shared.entry(k).or_insert(0) += 1;
                }
            }
            shared
                .into_iter()
                .map(|(k, s)| (k, s as f64 / (t.core.len() + b[k].core.len() - s) as f64))
                .max_by(|x, y| x.1.total_cmp(&y.1).then(y.0.cmp(&x.0)))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vectorizers::{ClassTfidf, CountVectorizer};

    fn docs(n: usize) -> Vec<String> {
        (0..n).map(|i| format!("document number {i} about topic {}", i % 3)).collect()
    }

    #[test]
    fn identical_runs_give_every_topic_with_its_documents_whatever_the_numbering() {
        let d = docs(30);
        let refs: Vec<&str> = d.iter().map(String::as_str).collect();
        let base: Vec<Topic> = (0..30).map(|i| (i % 3) as Topic).collect();
        let renumbered: Vec<Topic> = base.iter().map(|&t| [7, 2, 5][t as usize]).collect();
        let a = consensus_topics(&[base.clone(), base.clone(), base.clone()], &refs, "r", &ConsensusParams::default()).unwrap();
        let b = consensus_topics(&[renumbered.clone(), base.clone(), renumbered], &refs, "r", &ConsensusParams::default()).unwrap();
        assert_eq!(a.len(), 3);
        assert!(a.iter().all(|t| t.core.len() == 10 && t.recurrence == 1.0));
        let ids = |v: &[ConsensusTopic]| {
            let mut x: Vec<String> = v.iter().map(|t| t.id.clone()).collect();
            x.sort();
            x
        };
        assert_eq!(ids(&a), ids(&b), "ids must not depend on topic numbers or run order");
    }

    #[test]
    fn rare_topics_are_dropped_and_unsteady_documents_leave_the_core() {
        let d = docs(12);
        let refs: Vec<&str> = d.iter().map(String::as_str).collect();
        // Topic 0: documents 0..6 in every run, except document 5 drops out in run 2.
        // Topic 1: documents 6..12 only in run 0; elsewhere outliers.
        let r0: Vec<Topic> = (0..12).map(|i| if i < 6 { 0 } else { 1 }).collect();
        let mut r1: Vec<Topic> = (0..12).map(|i| if i < 6 { 0 } else { OUTLIER }).collect();
        let mut r2 = r1.clone();
        r2[5] = OUTLIER;
        r1[0] = 0;
        let t = consensus_topics(&[r0, r1, r2], &refs, "r", &ConsensusParams::default()).unwrap();
        assert_eq!(t.len(), 1, "the topic found in one run of three is dropped");
        assert_eq!(t[0].core, vec![0, 1, 2, 3, 4], "document 5 is in the topic in 2 of 3 runs, under 0.8");
        let m5 = t[0].membership.iter().find(|(i, _)| *i == 5).map(|&(_, s)| s);
        assert_eq!(m5, Some(2.0 / 3.0), "but its graded membership keeps it at 2 of 3");
        let one: Vec<Topic> = vec![0; 12];
        assert!(consensus_topics(&[one], &refs, "r", &ConsensusParams::default()).is_err(), "fewer than two runs is an error");
    }

    #[test]
    fn the_address_follows_the_recipe_and_the_core_text() {
        let base = consensus_id("recipe", &["a", "b"]);
        assert_eq!(base, consensus_id("recipe", &["b", "a"]), "order doesn't matter");
        assert_ne!(base, consensus_id("other recipe", &["a", "b"]));
        assert_ne!(base, consensus_id("recipe", &["a", "c"]));
        assert_eq!(base.len(), 64);
    }

    #[test]
    fn describe_gives_class_tfidf_words_and_unit_centroids() {
        let d: Vec<String> = (0..20).map(|i| if i < 10 { format!("apple banana fruit {i}") } else { format!("engine wheel car {i}") }).collect();
        let refs: Vec<&str> = d.iter().map(String::as_str).collect();
        let run: Vec<Topic> = (0..20).map(|i| (i / 10) as Topic).collect();
        let mut t = consensus_topics(&[run.clone(), run], &refs, "r", &ConsensusParams::default()).unwrap();
        let e = Matrix::new(20, 2, (0..20).flat_map(|i| if i < 10 { [3.0, 4.0] } else { [0.0, 2.0] }).collect()).unwrap();
        let opts = DescribeOptions { top_n: 3, embeddings: Some(&e), anchor_k: 2, recipe: "r", ..DescribeOptions::default() };
        describe(&mut t, &refs, &mut CountVectorizer::default(), &mut ClassTfidf::new(), &opts).unwrap();
        let fruit = t.iter().find(|x| x.core.contains(&0)).unwrap();
        let words: Vec<&str> = fruit.words.iter().map(|(w, _)| w.as_str()).collect();
        assert!(words.contains(&"apple") && words.contains(&"fruit"), "{words:?}");
        let c = fruit.centroid.as_ref().unwrap();
        assert!((c[0] - 0.6).abs() < 1e-6 && (c[1] - 0.8).abs() < 1e-6);
        // Every fruit document is equally close, so the anchors are the lowest indices.
        assert_eq!(fruit.anchors, vec![0, 1]);
        assert_eq!(fruit.anchor_id.as_deref(), Some(consensus_id("r", &[refs[0], refs[1]]).as_str()));
    }

    #[test]
    fn matching_relates_overlapping_cores() {
        let mk = |core: Vec<usize>| ConsensusTopic {
            id: String::new(),
            membership: core.iter().map(|&i| (i, 1.0)).collect(),
            core,
            recurrence: 1.0,
            matched: vec![],
            words: vec![],
            centroid: None,
            anchors: vec![],
            anchor_id: None,
        };
        let a = vec![mk(vec![0, 1, 2, 3]), mk(vec![10, 11])];
        let b = vec![mk(vec![20]), mk(vec![1, 2, 3, 4])];
        let m = match_consensus(&a, &b);
        assert_eq!(m[0], Some((1, 3.0 / 5.0)));
        assert_eq!(m[1], None);
    }
}
