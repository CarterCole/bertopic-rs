# Would upstream want our changes? rune-umap and hdbscan-rs

Research only, nothing sent. Written 2026-11-30 from public sources: GitHub and crates.io
read-only GET requests (`gh api`, `curl`), plus the two upstream trees at the commits linked
below. Nobody was contacted, commented on, starred, forked or filed against. Anything I infer
rather than read is marked **(inference)**.

## Recommendations

| | rune-umap (`alexile/runes`) | hdbscan-rs (`JasonLovesDoggo/hdbscan-rs`) |
|---|---|---|
| **Recommendation** | **Open one small issue first. Do not send the patch series.** Keep the vendored copy whatever happens. | **Offer a small pull request now**: two parity fixes plus tests. Hold the `approximate_predict` rewrite. |
| Why | No stated goal of matching umap-learn, so most of our changes are behaviour changes. The patch is large (about 840 new lines and 400 changed). Tiny user base, no outside contribution has ever happened, and no CI to check a patch against. Only two of our ten changes explain nearly all of the gain. | The project states the goal ("compatible with scikit-learn", "drop-in" for BERTopic), so these are bug fixes by its own standard. The fixes are small and testable against fixtures it already generates. A real downstream (Langfuse) uses the crate. |
| Expect | A reply is plausible **(inference)**: the maintainer commits daily and released three versions in two days, and SECURITY.md promises acknowledgement within a few days (for security reports). A merge is a gamble. | Possibly silence. The maintainer's last commit was 2026-05-14, and the only outside issue has had no reply for 21 days. |
| Our own use | Unchanged either way: we still need the patched copy for the changes that stay local. | Unchanged either way: `bertopic-cluster` keeps its own condensed tree, selection and probabilities. |

One thing the answer does not change: `bertopic-reduce` depends on
`rune-umap = { path = "vendor/rune-umap" }`
([Cargo.toml:11](../crates/bertopic-reduce/Cargo.toml)), and a crate with a path-only
dependency cannot be published to crates.io. A merge-and-release upstream would fix that, but
we cannot schedule it. So the publishing plan needs its own answer (inline the code as a module,
or publish a renamed fork under the MIT notice), not "wait for upstream". `hdbscan-rs` is an
ordinary crates.io dependency ([Cargo.toml:11](../crates/bertopic-cluster/Cargo.toml)) and
does not have this problem.

---

## 1. rune-umap

### Maintenance

- Last commit to the repository: 2026-11-20 19:42 UTC, ten days before this assessment
  ([commits](https://github.com/alexile/runes/commits/master)). Last commit touching the crate:
  [`8d430a8`](https://github.com/alexile/runes/commit/8d430a8), 2026-11-13, which is the content
  of 0.2.2 (published 22 seconds later, per [crates.io](https://crates.io/api/v1/crates/rune-umap)).
  So our vendored 0.2.2 is the current upstream head for that path.
- Releases: [0.1.0 on 2026-05-31, then 0.2.0 on 2026-11-12, 0.2.1 and 0.2.2 on 2026-11-13](https://crates.io/crates/rune-umap/versions):
  five and a half months of nothing, then three in two days.
- The crate's own history is three commits: the initial import
  ([`da9c0e6`](https://github.com/alexile/runes/commit/da9c0e6)), a public `knn` module
  ([`b8265b6`](https://github.com/alexile/runes/commit/b8265b6)), and a fix for spectral-init
  eigenvector signs plus input validation (`8d430a8`). See
  [the path's history](https://github.com/alexile/runes/commits/master/crates/ml/rune-umap).
  `8d430a8` edits the same spectral code our change 7 replaces, so a patch touching it would need
  a rebase against whatever lands next.
- Open issues: none, and none have ever been filed. The repository has issues enabled
  ([API](https://api.github.com/repos/alexile/runes)); the issue list holds one item, a
  Dependabot PR (below).

### Outside contributions

None. [PR #1](https://github.com/alexile/runes/pull/1) is Dependabot's, closed by Dependabot
itself about eight minutes after opening ("no longer updatable"). There are no other pull requests or
issues in any state ([issues API, state=all](https://api.github.com/repos/alexile/runes/issues?state=all)).
There is no merge speed or review style to report, because nothing has been submitted. The only
outside signal is one star, on 2026-11-18
([events](https://api.github.com/repos/alexile/runes/events)).

### Users

- Downloads: [369 total, 268 in the last 90 days](https://crates.io/api/v1/crates/rune-umap),
  nearly all of them on two days in September
  ([daily series](https://crates.io/api/v1/crates/rune-umap/downloads): 88 on 2026-09-03, 46 on
  2026-09-02) **(inference: crawlers or mirrors)**.
- Reverse dependencies on crates.io: [none](https://crates.io/crates/rune-umap/reverse_dependencies)
  ([API](https://crates.io/api/v1/crates/rune-umap/reverse_dependencies?per_page=100): `total: 0`).
- Dependents on GitHub: a [code search for `rune-umap` in `Cargo.toml`](https://github.com/search?q=rune-umap+filename%3ACargo.toml&type=code)
  returns only the monorepo itself. We are probably the only real user. Nobody else is waiting
  for these fixes.

### Stated goals

It does **not** claim to match umap-learn. The [README](https://github.com/alexile/runes/blob/2f4dd839b1784697bd26ec04df729ca1989c5daf/crates/ml/rune-umap/README.md)
and [crate docs](https://github.com/alexile/runes/blob/2f4dd839b1784697bd26ec04df729ca1989c5daf/crates/ml/rune-umap/src/lib.rs)
describe the UMAP algorithm in general terms, and say nothing about reproducing umap-learn's
output. The one mention of a reference is a doc comment on `local_rho`
([graph.rs L35-L37](https://github.com/alexile/runes/blob/2f4dd839b1784697bd26ec04df729ca1989c5daf/crates/ml/rune-umap/src/graph.rs#L35-L37)).
Its quality tests check absolute properties, [trustworthiness above 0.9 and clusters staying
apart](https://github.com/alexile/runes/blob/2f4dd839b1784697bd26ec04df729ca1989c5daf/crates/ml/rune-umap/tests/quality.rs#L70-L100),
not agreement with Python. The sibling crates do claim scikit-learn parity where the author means
it (`rune-linear-model` and `rune-ml-metrics` say "matching scikit-learn" in the
[ML group README](https://github.com/alexile/runes/blob/2f4dd839b1784697bd26ec04df729ca1989c5daf/crates/ml/README.md)),
so the author does state parity where it is intended, and UMAP makes no such claim.

Consequence: we cannot argue "this is a bug against the reference". Changes that alter what
existing parameters mean (what `n_neighbors` counts, the smoothing floor) are behaviour changes
and need an opt-in flag or a major version.

### Fit with what we changed

No existing issue or PR covers any of it (none exist). Our ten changes, from
[CHANGES.md](../crates/bertopic-reduce/vendor/rune-umap/CHANGES.md), and how each would land:

| # | Change | Where | What it is | Upstream disposition |
|---|---|---|---|---|
| 1 | kNN counts the point itself | `lib.rs` | Changes what `n_neighbors` means for every user | Flag only |
| 2 | Smoothing: skip self column, floor the bandwidth | `graph.rs` | Parity | Flag only |
| 3 | Zero-weight self edges | `graph.rs` | Parity | Flag only |
| 4 | Learning-rate schedule off by one epoch | `layout.rs` | Parity, tiny effect | Flag only |
| 6 | Prune edges lighter than `max/n_epochs` | `lib.rs` | Parity; the SGD never sampled them | Flag only or skip |
| 7 | Port of umap-learn's `spectral_layout` | new `spectral.rs`, 841 lines | Exact eigenvectors, and a layout for disconnected graphs (upstream falls back to random: see its [README](https://github.com/alexile/runes/blob/2f4dd839b1784697bd26ec04df729ca1989c5daf/crates/ml/rune-umap/README.md) parameter table). **No measurable effect** on cluster agreement | Separate, later, only if asked |
| 8 | SGD samples both directions of every edge | `layout.rs` | Quality; doubles the edge work | **The one worth offering** |
| 9 | umap-learn's negative-sample schedule | `layout.rs` | Quality | With 8 |
| 5, 10 | Test follow-up; public `try_graph`/`try_initial_layout` for our parity tests | | Ours only | Do not send |

Diff against upstream head, counted as changed lines on both sides of a `diff`
(`diff upstream vendored | grep -c '^[<>]'`): `layout.rs` 221, `lib.rs` 150, `graph.rs` 24,
`rng.rs` 7, plus `spectral.rs` as a new 841-line file. Our copy also drops the binary, tests and
`cli` feature.

Where the gain comes from, which governs what is worth sending. Mean ARI of HDBSCAN(`min_cluster_size=10`)
on the UMAP output against BERTopic's topics, 240 documents, seeds 1-20 (from the spectral-init
session's hand-over, `bertopic-reduce-spectral-handover.md` in the shared notes folder; the table
is not in the repo):

| Variant | Mean ARI |
|---|---|
| Upstream 0.2.2 | 0.458 |
| + our spectral port (change 7) | 0.439 (no effect) |
| + both-direction SGD (8) | 0.550 |
| + negative-sample schedule (9) | 0.593 |

With a per-seed standard deviation near 0.1, the 20-seed mean has a standard error near 0.02, so
8 is clearly real and 9 is about two standard errors. Over seeds 1-50 with seed 42 excluded (it is
the reference run), the final result is 0.562 (sd 0.118) against umap-learn's own 0.578 (sd
0.082); the difference of -0.016 has standard error 0.021, so it is within noise
([CHANGES.md](../crates/bertopic-reduce/vendor/rune-umap/CHANGES.md)). The headline "0.44 to 0.56"
therefore credits two of ten changes.

### Licence and contribution terms

MIT, "Copyright (c) 2026 alexile" ([LICENSE](https://github.com/alexile/runes/blob/master/LICENSE)),
declared on [crates.io](https://crates.io/crates/rune-umap) and in the
[workspace manifest](https://github.com/alexile/runes/blob/2f4dd839b1784697bd26ec04df729ca1989c5daf/Cargo.toml).
No CONTRIBUTING file, CLA or DCO: [the community profile](https://api.github.com/repos/alexile/runes/community/profile)
lists no contributing guide, code of conduct, issue template or PR template. GitHub's terms
([section D.6, Contributions Under Repository License](https://docs.github.com/en/site-policy/github-terms/github-terms-of-service#6-contributions-under-repository-license))
license a contribution under the repository's licence, so a patch would be MIT. Our vendored
copy keeps the upstream MIT notice, as the licence requires.

### Repository shape

- A monorepo of **259 crates** in 12 groups, laid out as `crates/<group>/<rune-crate>`
  ([tree](https://api.github.com/repos/alexile/runes/git/trees/master?recursive=1): chain 33,
  common 58, net 48, axum 27, ts 17, geo 16, stream 14, secops 14, ml 12, web 12, train 5,
  graph 3). The [README](https://github.com/alexile/runes/blob/master/README.md) is a table of
  the groups. `rune-umap` sits in the [ML group](https://github.com/alexile/runes/tree/master/crates/ml)
  next to `rune-hdbscan`, `rune-pca`, `rune-tsne` and `rune-ml-core`, which it depends on.
- One person: [SECURITY.md](https://github.com/alexile/runes/blob/master/SECURITY.md) says
  "This is a one-person project", and all
  [194 commits](https://api.github.com/repos/alexile/runes/commits?per_page=100) are by `alexile`.
- Production rate: the 194 commits fall on three days (21 on 2026-11-12, 125 on 11-13, 48 on
  11-20). On 11-20 five crates (GEMM, low-precision formats, attention, fused kernels and
  optimisers, which are the five crates of the `train` group) land between 19:07 and 19:42 UTC
  ([`c6ea5c7`](https://github.com/alexile/runes/commit/c6ea5c7),
  [`cb10bfd`](https://github.com/alexile/runes/commit/cb10bfd),
  [`fac6ed0`](https://github.com/alexile/runes/commit/fac6ed0),
  [`b094710`](https://github.com/alexile/runes/commit/b094710),
  [`2f4dd83`](https://github.com/alexile/runes/commit/2f4dd83)).
- The history begins with one commit, "runes: small, focused Rust crates"
  ([`da9c0e6`](https://github.com/alexile/runes/commit/da9c0e6), 2026-11-12), although the
  repository was created on 2026-05-01 and `rune-umap` 0.1.0 shipped on 2026-05-31
  ([API](https://api.github.com/repos/alexile/runes)). **(inference)** the history was reset.
- No working CI. The only workflow is [Dependabot](https://api.github.com/repos/alexile/runes/actions/workflows).
  The single `ci` run, on 2026-11-12, failed
  ([runs](https://github.com/alexile/runes/actions)), and the README badge still links to a
  `ci.yml` that does not exist (`.github/` returns 404). Across all 37 runs: 27 cancelled, 9
  failed, 1 succeeded.

**Read:** produced in bulk at a pace one person could not review line by line, which is
consistent with heavy automation **(inference; I cannot tell the tooling, and it is not by itself
a reason to dismiss the crate)**. It is curated in the sense that the author reacts to
correctness problems (`8d430a8`, and detailed docs and validation in the crate), but there is no
review process, no CI and no history of taking outside code. A large unsolicited patch to one
crate out of 259 is likely to be skimmed at best, and nothing mechanical would run against it.

---

## 2. hdbscan-rs

### Maintenance

- Last commit 2026-05-14 ([`2ac3b96`](https://github.com/JasonLovesDoggo/hdbscan-rs/commit/2ac3b96afb0ac741a4612c1f212da21d2f58cadb),
  a merge): six and a half months of silence, on a project whose first 74 commits are from
  2026-02-28 to 2026-03-13 ([commits](https://github.com/JasonLovesDoggo/hdbscan-rs/commits/main)).
- Last release 0.6.1 on 2026-03-13; eight releases between 2026-03-12 and 2026-03-13
  ([crates.io versions](https://crates.io/crates/hdbscan-rs/versions),
  [tags](https://github.com/JasonLovesDoggo/hdbscan-rs/tags)). Since then, nothing. The Python
  wheel has the same cadence ([PyPI](https://pypi.org/project/hdbscan-rs/)).
- Open: [issue #3](https://github.com/JasonLovesDoggo/hdbscan-rs/issues/3) (an outside user, filed
  2026-11-09, no reply in 21 days) and [PR #2](https://github.com/JasonLovesDoggo/hdbscan-rs/pull/2)
  (the maintainer's own README PR, open since 2026-05-14). `open_issues_count` is 2
  ([API](https://api.github.com/repos/JasonLovesDoggo/hdbscan-rs)).
- Early commit timestamps are round numbers (for example 2026-03-12T17:15:00Z, in the
  [history](https://github.com/JasonLovesDoggo/hdbscan-rs/commits/main)), and 52 of the 76
  commits are dated 2026-03-12 **(inference: rewritten or backdated history)**. Not material to
  the decision.

### Outside contributions

None merged. The repository has [three issues and PRs in total](https://api.github.com/repos/JasonLovesDoggo/hdbscan-rs/issues?state=all):
[PR #1](https://github.com/JasonLovesDoggo/hdbscan-rs/pull/1) is the maintainer's own (branch
`codex-hdbscan-postprocess-benchmarks-v2`, 1,222 lines added, 13 files, merged the same day it was
opened, no review comments); PR #2 is also the maintainer's and unmerged; issue #3 is the only
outside item. [Contributors](https://api.github.com/repos/JasonLovesDoggo/hdbscan-rs/contributors):
one, with 76 commits. So there is no merge speed to measure, and no sign of review beyond CI.

Issue #3 matters for us twice. It is an outside user who read the code, found a parity gap
(`min_samples` counts the point itself, unlike the standalone `hdbscan` package), offered a PR,
and is waiting. That matches what our own survey found and what
[Langfuse](https://github.com/langfuse/langfuse/blob/b8bacc5be6d5081f944422e2a8bcd6ce20b2037c/packages/native/src/topics.rs#L86-L87)
works around with `min_samples + 1`. And it shows what a courteous contribution here currently
gets: no answer in three weeks.

### Users

- Downloads: [192,414 total, 192,263 in the last 90 days](https://crates.io/api/v1/crates/hdbscan-rs/downloads),
  rising from 817 in September to 69,598 in October and 121,848 in November. 192,270 of the total
  are for 0.6.1; every other version has about 20.
- Reverse dependencies on crates.io: [none](https://crates.io/crates/hdbscan-rs/reverse_dependencies)
  (`total: 0`, [API](https://crates.io/api/v1/crates/hdbscan-rs/reverse_dependencies?per_page=100)).
- GitHub dependents ([code search](https://github.com/search?q=hdbscan-rs+filename%3ACargo.toml&type=code)):
  - **Langfuse** (38k stars, [`packages/native/Cargo.toml` line 18](https://github.com/langfuse/langfuse/blob/b8bacc5be6d5081f944422e2a8bcd6ce20b2037c/packages/native/Cargo.toml#L18),
    `hdbscan-rs = { version = "=0.6.1" }`), clustering traces into topics in
    [`topics.rs`](https://github.com/langfuse/langfuse/blob/b8bacc5be6d5081f944422e2a8bcd6ce20b2037c/packages/native/src/topics.rs#L84-L91),
    which is the BERTopic use case. Two more repositories match the same search with the same
    `packages/native/Cargo.toml` path ([neubirdai/langfuse](https://github.com/neubirdai/langfuse),
    [MONTIKARLOS/llm-observability](https://github.com/MONTIKARLOS/llm-observability));
    **(inference)** a fork and a copy, which I did not open further.
  - [Construction-Hazard-Detection](https://github.com/yihong1120/Construction-Hazard-Detection/blob/6d47683116ea2548c6f65b5ba43c6c219536df9c/native/postprocess-core/Cargo.toml#L16)
    (352 stars, optional dependency) and [Confuse](https://github.com/ulinwang/Confuse/blob/8f0b654355bde18d449be459abec97a91d7d4b7b/Cargo.toml#L12)
    (1 star).
  - The three I opened all pin `=0.6.1` exactly. **(inference)** Langfuse's CI and image builds explain the download
    figures, since nothing else on crates.io depends on it. A release with our fixes would not
    reach any of them until they bump the pin; Langfuse already vendors crates it needs to change
    ([PR 21170](https://github.com/langfuse/langfuse/pull/21170), vendoring `holomap`).
- Python wheel: [593 downloads in the last month](https://pypistats.org/api/packages/hdbscan-rs/recent).
- 7 stars, 1 fork ([API](https://api.github.com/repos/JasonLovesDoggo/hdbscan-rs)).

### Stated goals

Parity with the Python implementations is the headline claim, in three places:

- [README line 3 and Features](https://github.com/JasonLovesDoggo/hdbscan-rs/blob/2ac3b96afb0ac741a4612c1f212da21d2f58cadb/README.md?plain=1#L48):
  "labels, probabilities, outlier scores, and condensed tree all match the reference Python
  implementation (ARI > 0.99 across fixture suite)".
- [README_PYTHON.md L48-L57](https://github.com/JasonLovesDoggo/hdbscan-rs/blob/2ac3b96afb0ac741a4612c1f212da21d2f58cadb/README_PYTHON.md?plain=1#L48-L57):
  a BERTopic section, "Labels, probabilities, and outlier scores are all compatible".
- [Cargo description](https://github.com/JasonLovesDoggo/hdbscan-rs/blob/2ac3b96afb0ac741a4612c1f212da21d2f58cadb/Cargo.toml):
  "compatible with scikit-learn".

So differences from Python's output are bugs by the project's own standard. Three differences
that I read from the code, against both
[scikit-learn](https://github.com/scikit-learn/scikit-learn/blob/90ef87a79e959dd6969bc67c2ef1cbb65a11389d/sklearn/cluster/_hdbscan/_tree.pyx)
and [`hdbscan`](https://github.com/scikit-learn-contrib/hdbscan/blob/a70b7b7728159baa37a1200be5fb1ac8289cc284/hdbscan/_hdbscan_tree.pyx):

1. **Fall-out points get the wrong lambda.** When a subtree smaller than `min_cluster_size`
   leaves a cluster, scikit-learn and `hdbscan` emit every one of its points at the **split
   node's** `lambda_value = 1/distance`
   ([sklearn `_tree.pyx` L191-L233](https://github.com/scikit-learn/scikit-learn/blob/90ef87a79e959dd6969bc67c2ef1cbb65a11389d/sklearn/cluster/_hdbscan/_tree.pyx#L191-L233),
   [hdbscan `_hdbscan_tree.pyx` L124-L188](https://github.com/scikit-learn-contrib/hdbscan/blob/a70b7b7728159baa37a1200be5fb1ac8289cc284/hdbscan/_hdbscan_tree.pyx#L124-L188)).
   `hdbscan-rs` emits each point at its **own merge level**
   ([`condensed_tree.rs` L233-L235](https://github.com/JasonLovesDoggo/hdbscan-rs/blob/2ac3b96afb0ac741a4612c1f212da21d2f58cadb/src/condensed_tree.rs#L233-L235):
   `child_lambda = f64::max(lambda, h.lambda)`), while its own doc comment says it
   "Matches sklearn's `_condense_tree` behavior"
   ([L19-L21](https://github.com/JasonLovesDoggo/hdbscan-rs/blob/2ac3b96afb0ac741a4612c1f212da21d2f58cadb/src/condensed_tree.rs#L19-L21)).
   The comment misdescribes sklearn. On our 240-point fixture this gives 78 of 240 points a
   different lambda; cluster rows and labels happened to agree, but stabilities and probabilities
   differ (survey in `bertopic-cluster-survey.md`, shared notes folder). Because stability sums
   over these rows, EOM selection can in principle change on other data, so this is a
   correctness bug and not only a probability one. I did not measure how often it flips labels.
2. **Membership probability uses a different formula.**
   `hdbscan-rs` computes `(λ - λ_birth) / (λ_max - λ_birth)`
   ([`membership.rs` L7](https://github.com/JasonLovesDoggo/hdbscan-rs/blob/2ac3b96afb0ac741a4612c1f212da21d2f58cadb/src/membership.rs#L7)).
   `hdbscan` and scikit-learn compute `min(λ, λ_max) / λ_max`
   ([hdbscan `get_probabilities` L495-L533](https://github.com/scikit-learn-contrib/hdbscan/blob/a70b7b7728159baa37a1200be5fb1ac8289cc284/hdbscan/_hdbscan_tree.pyx#L495-L533),
   [sklearn L515-L552](https://github.com/scikit-learn/scikit-learn/blob/90ef87a79e959dd6969bc67c2ef1cbb65a11389d/sklearn/cluster/_hdbscan/_tree.pyx#L515-L552)).
   A point that leaves at the cluster's birth lambda gets 0 in one and `λ_birth/λ_max` in the
   other. The cross-implementation test never catches it: it computes the probability RMSE
   against the sklearn fixtures and then asserts only that the number is finite
   ([`cross_impl.rs` L250-L251](https://github.com/JasonLovesDoggo/hdbscan-rs/blob/2ac3b96afb0ac741a4612c1f212da21d2f58cadb/tests/integration/cross_impl.rs#L250-L251)).
3. **`approximate_predict` is a heuristic.** The code says so: "Simple heuristic"
   ([`prediction.rs` L74](https://github.com/JasonLovesDoggo/hdbscan-rs/blob/2ac3b96afb0ac741a4612c1f212da21d2f58cadb/src/prediction.rs#L74)),
   scaling the nearest neighbour's probability by a core-distance ratio
   ([L94](https://github.com/JasonLovesDoggo/hdbscan-rs/blob/2ac3b96afb0ac741a4612c1f212da21d2f58cadb/src/prediction.rs#L94)),
   where `hdbscan` walks the condensed tree. The Python README presents it as the drop-in method
   ([README_PYTHON L78](https://github.com/JasonLovesDoggo/hdbscan-rs/blob/2ac3b96afb0ac741a4612c1f212da21d2f58cadb/README_PYTHON.md?plain=1#L78)).

I have not run `hdbscan-rs` here (it would mean cloning and building untrusted code, outside
"public sources only"), so the size of the probability differences on its own fixtures is
unmeasured. Our 0.263 probability gap in `bertopic-cluster`'s notes is for the whole pipeline
against `hdbscan` and includes MST tie-order noise, so do not quote it as the effect of these
three differences.

### Fit with what we changed

No existing issue or PR covers any of this. The nearest is issue #3 (the `min_samples`
convention, documentation only), which our survey independently confirms. Our port in
`bertopic-cluster` ([condensed.rs](../crates/bertopic-cluster/src/condensed.rs), 346 lines, plus
[parity tests](../crates/bertopic-cluster/tests/parity.rs)) reproduces `hdbscan` 0.8.44's
condensed tree row for row and probabilities to 1e-12 when fed `hdbscan`'s own linkage. That
is the evidence base for the fixes, but the code is not a drop-in: it uses our own types, so the
upstream change is a rewrite of three small spots, not a transplant.

### Licence and contribution terms

Declared "MIT OR Apache-2.0" in [Cargo.toml](https://github.com/JasonLovesDoggo/hdbscan-rs/blob/2ac3b96afb0ac741a4612c1f212da21d2f58cadb/Cargo.toml)
and the [README](https://github.com/JasonLovesDoggo/hdbscan-rs/blob/2ac3b96afb0ac741a4612c1f212da21d2f58cadb/README.md?plain=1#L127-L129)
("Licensed under either of ... at your option"). The repository contains **no licence files**:
the README links to `LICENSE-APACHE` and `LICENSE-MIT`, both return 404
([contents API](https://api.github.com/repos/JasonLovesDoggo/hdbscan-rs/contents)), and GitHub
reports `license: null` ([repo API](https://api.github.com/repos/JasonLovesDoggo/hdbscan-rs)).
No CONTRIBUTING file, no CLA, and the README has no "unless you state otherwise, contributions are
dual-licensed" clause. Under [GitHub's terms D.6](https://docs.github.com/en/site-policy/github-terms/github-terms-of-service#6-contributions-under-repository-license)
a contribution to a repository "containing notice of a license" is licensed on the same terms, and
the README is such a notice. Low risk, but a contributor cannot point at a licence file. Not our
problem to fix in a PR. If we ship binaries that include `hdbscan-rs`, the missing texts are for
us to supply from the standard MIT or Apache-2.0 wording.

### Repository shape

One crate, one maintainer, a `src/` of about two dozen files plus Python and WASM bindings behind features,
[CI](https://github.com/JasonLovesDoggo/hdbscan-rs/blob/2ac3b96afb0ac741a4612c1f212da21d2f58cadb/.github/workflows/ci.yml)
that runs `cargo test`, clippy with `-D warnings` and `fmt --check` on every push and PR (a patch
here would get a real check, unlike in `runes`), and [48 workflow runs](https://github.com/JasonLovesDoggo/hdbscan-rs/actions).
The README says "71 tests".

---

## 3. What the pull requests should look like if offered

### hdbscan-rs: one PR, two commits, no flags

Offer after Carter's go-ahead, not before.

1. **Fall-out lambda.** In `emit_fallout_subtree`, pass the split's lambda to every point of the
   subtree instead of `max(lambda, h.lambda)`; correct the doc comment. Test: a hand-built
   linkage where a fall-out subtree has internal merges at several distances, asserting every
   point's lambda equals the split's.
2. **Membership probability.** Switch to `min(λ, λ_max) / λ_max` (infinite and zero-`λ_max` cases
   as `hdbscan` has them). Test: tighten `cross_impl.rs` so that probabilities are compared with the
   fixtures' `expected_probabilities` within a tolerance (those fixtures already come from
   `tests/generate_fixtures.py` run against sklearn), in place of "is finite".
3. **Hold** `approximate_predict`. It needs the condensed tree kept in `PredictionData` and a
   port of `hdbscan`'s algorithm. Mention it in the PR text and let the maintainer say whether
   they want it.

No flag: the project documents sklearn parity, so the old output is the bug. Say plainly in the
PR that outputs change (probabilities for everyone, labels in rare cases) and that dependents
pinning `=0.6.1` are unaffected until they bump. Present numbers from **their** fixtures
(per-fixture probability RMSE and ARI, before and after, with the command that reproduces them),
and use our 78-of-240 result as one supporting data point, labelled as ours. Include the
scikit-learn and `hdbscan` source lines above, since the claim is checkable by reading them.
Keep it to the two fixes; do not mention bertopic-rs's own use beyond one line.

Separately, and only if Carter wants to help: reply to issue #3 with the confirmation that the
`+1` is needed for `hdbscan` migration, from our survey. That is a comment on an existing issue,
so it needs the same go-ahead.

### rune-umap: an issue, not a patch

Open one issue, titled for the symptom, not for "umap-learn parity": *"SGD samples each edge once
and repels only the lower-indexed end"*, with:

- what the loop does today versus the symmetric edge list umap-learn walks (our change 8), and the
  negative-sample count (change 9);
- the measurement that matters to this maintainer, using the metric their own tests already use:
  trustworthiness before and after (k=15, cosine: 0.904 to 0.910 on our 240-document fixture,
  against 0.912 for umap-learn; from `bertopic-reduce-handover.md` and
  `bertopic-reduce-spectral-handover.md`, shared notes folder, not in the repo), and the cost (fit about 90 ms to about 165 ms there, because the edge work doubles;
  +25% on 20 Newsgroups);
- the agreement figure with attribution, not the headline: mean ARI 0.458 to 0.550 from change 8
  and 0.593 from 9 over seeds 1-20; 0.562 against umap-learn's 0.578 over seeds 1-50 excluding
  seed 42, within noise. State that the spectral port added nothing, and that the 240-document
  fixture is ours;
- an offer to send a PR against `layout.rs` only, with a **builder option that defaults to the
  current behaviour** (for example `.sgd_schedule(SgdSchedule::UmapLearn)`), since doubling the
  work and changing the layout of every existing user's output is the kind of change a one-person
  maintainer will want to choose. If they prefer it as the default, that is their call to make.

If they ask for more, the next layers are, in order: changes 2, 3, 4 and 6 under one
`umap_learn_compatible(true)` option; change 1 only behind the same option, because it changes
what `n_neighbors` counts for every caller; the spectral port last, since it is 841 lines for no
measured effect, though it does give disconnected graphs a real layout. Never send the
`try_graph` and `try_initial_layout` additions.

Do not send a series up front. Nothing in the repository suggests it would be reviewed against
anything, the largest piece has no measured benefit, and the pieces that matter are two edits in
one file, which an issue can describe.

### Numbers, for both

- Say what the figure measures: HDBSCAN agreement with BERTopic's topics on 240 documents,
  seeds 1-50 excluding 42. It is a proxy for "the same topics", not a quality score.
- Give means with sd and the standard error of the difference, not seed-5 results. Five seeds is
  too few: the per-seed sd is about 0.1 (see the spectral-init hand-over cited in section 1).
- Show the attribution table, not the endpoint.
- Always give the cost next to the gain.
- Ship a reproduction the maintainer can run without Python: a committed JSON of umap-learn's
  output and the script that wrote it, as `pyref/bertopic-reduce-spectral.py` does for ours.

## 4. What I could not determine

- How quickly either maintainer answers outside contributors. rune-umap has no outside interaction
  to observe, and hdbscan-rs has one unanswered issue.
- Whether `runes` was written with generative tooling. The pace and commit shape suggest
  automation; that is inference from timestamps, not knowledge.
- The probability and label differences of `hdbscan-rs` on its own fixtures (not run).
- Why `hdbscan-rs` has 192k downloads with no crates.io dependents. The pinned dependents above
  fit **(inference)**, but crates.io does not show who downloads.
- The contents of the patch series in progress on `claude/umap-upstream-1cd78c`: that branch had
  no commits beyond `main` when I looked, so its split may differ from the table in section 1.
