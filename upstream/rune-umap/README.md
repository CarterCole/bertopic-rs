# rune-umap: the vendored changes as an upstream patch series

**Status: prepared, not submitted.** Nothing here has been pushed, opened or sent to
anyone. Submitting it to [alexile/runes](https://github.com/alexile/runes) is Carter's
call; the cover letter below is a draft for that pull request.

The nine patches turn the changes bertopic-rs made to its vendored copy of rune-umap 0.2.2
(`crates/bertopic-reduce/vendor/rune-umap`, listed in its `CHANGES.md`) into a series
against upstream:

- **Base:** `alexile/runes` master at `2f4dd83`. rune-umap is unchanged there since
  `8d430a8`, the commit published as 0.2.2. The patch files carry `base-commit: 2f4dd83…`.
- **End state:** at the end of the series, rune-umap computes bit for bit what the vendored
  copy computes (graph, initial layout, fit, transform, supervised and semi-supervised
  fits; 30 configurations checked, see *Verification*). Every number bertopic-rs measured
  on the vendored copy therefore holds for the series.
- **Apply:** `git am upstream/rune-umap/0*.patch` in a clone of alexile/runes. The patches
  are authored as `Carter Cole <carter@cartercole.com>`, and each commit message ends with
  a `Co-Authored-By: Claude` line; change either before sending if needed.

## The series

| # | Patch | What it matches in umap-learn 0.6.0 | Changes results for existing users? |
|---|---|---|---|
| 1 | `fix(rune-umap)!: count the point itself in n_neighbors, as umap-learn does` | the kNN row starts with the point; `smooth_knn_dist` sums columns `1..k`; `compute_membership_strengths` gives the self edge no weight | **Yes, and the meaning of `n_neighbors` changes**: the same value gives one neighbour fewer |
| 2 | `fix(rune-umap): floor the smoothing bandwidth at umap-learn's MIN_K_DIST_SCALE` | `smooth_knn_dist`'s floor of `1e-3 ×` mean distance | Only for points with ties or duplicates at `ρ` |
| 3 | `fix(rune-umap): hold the learning rate for two epochs, as umap-learn does` | the legacy `alpha` recurrence (epochs 0 and 1 at the initial rate) | Yes, slightly |
| 4 | `fix(rune-umap): prune edges the SGD never samples before the initialisation` | `simplicial_set_embedding` drops edges below `max / n_epochs` | Through the spectral initialisation only |
| 5 | `fix(rune-umap): scale the initial layout as umap-learn's legacy pipeline does` | `noisy_scale_coords(10, 1e-4)`, then each column min-max to `[0, 10]` | Yes, every fit |
| 6 | `fix(rune-umap): port umap-learn's spectral_layout` | `spectral_layout`: Laplacian eigenvectors as scipy's `eigsh(which="SM", v0=ones)` finds them, `multi_component_layout` for disconnected graphs | Yes, with spectral init; disconnected graphs no longer fall back to random |
| 7 | `fix(rune-umap): sample every edge from both ends, as umap-learn's SGD does` | the COO walk over both directions of every edge | Yes; the SGD does twice the work |
| 8 | `fix(rune-umap): draw negative samples on umap-learn's schedule` | `int((n − next) / eps_neg)` negatives per sample, from all `n` points | Yes |
| 9 | `feat(rune-umap): expose the fuzzy graph and the initial layout` (optional) | — (`Umap::try_graph`, `Umap::try_initial_layout`) | No: new API only |

Each commit message explains the umap-learn behaviour, cites the source lines in
umap-learn 0.6.0 (`umap/umap_.py`, `umap/layouts.py`, `umap/spectral.py`), names its tests
and states its behaviour change. Patches 7 and 8 close the cluster-structure gap; 1–6 make
the graph and the starting layout umap-learn's.

The split differs from the vendored `CHANGES.md` in one place. The kNN self-inclusion, the
smoothing sum skipping column 0, and the zero-weight self edge are one patch (1): any one
of them alone leaves an incoherent state. The self column would either add 1 to every
membership sum or survive the fuzzy union as a self-loop of weight 1.

## Cover letter (draft pull request description)

> **rune-umap: follow umap-learn's default pipeline (graph, initialisation and SGD)**
>
> We use rune-umap in a Rust port of BERTopic and compared it stage by stage with
> umap-learn 0.6.0's default pipeline (`compatibility_layout=True`, the 0.5.x behaviour).
> The graph differed in small ways, and the layout in two that change cluster structure.
> On 240 sentence embeddings with BERTopic's settings (`n_neighbors=15`,
> `n_components=5`, `min_dist=0`, cosine), HDBSCAN on rune-umap's output agreed with
> BERTopic's reference topics at a mean ARI of 0.44, against 0.58 on umap-learn's output.
>
> This series makes each stage follow umap-learn's, one behaviour per commit, each citing
> the umap-learn source it matches and carrying tests:
>
> 1. `n_neighbors` counts the point itself, as in umap-learn (**changes what the
>    parameter means**: the same value gives one neighbour fewer);
> 2. the smoothing bandwidth is floored at umap-learn's `MIN_K_DIST_SCALE`;
> 3. the learning rate holds for two epochs before decaying, as umap-learn's;
> 4. edges the SGD would never sample are pruned before the initialisation;
> 5. the initial layout is scaled as umap-learn scales it (largest `|x|` 10 plus
>    `N(0, 1e-4)` noise, then each axis to `[0, 10]`);
> 6. the spectral initialisation is a port of umap-learn's `spectral_layout`
>    (thick-restart Lanczos from `v0 = ones`, as scipy's `eigsh`; disconnected graphs laid
>    out per component instead of falling back to random);
> 7. the SGD samples every edge from both ends, as umap-learn's COO walk does. Previously
>    each edge was sampled once and only its lower-indexed end was repelled;
> 8. negative samples follow umap-learn's schedule;
> 9. (optional) `Umap::try_graph` and `Umap::try_initial_layout` expose the two stages for
>    comparison with other implementations.
>
> **Results.** After the series:
>
> - On the 240-document set, the fuzzy graph matches umap-learn's edge for edge (weights
>   within 4.1e-7; umap-learn works in f32).
> - The spectral initialisation spans scipy's eigenvectors to 1.3e-4 rad.
> - The 15-NN overlap with umap-learn's embedding rises from 0.835 to 0.877, and
>   trustworthiness from 0.904 to 0.910 (umap-learn 0.912).
> - HDBSCAN agreement rises from 0.44 to 0.562 (mean over seeds 1–50 without 42), against
>   umap-learn's 0.578 (difference 0.016, standard error 0.021).
>
> On scikit-learn's digits (reproducible with the scripts in `tools/`), trustworthiness
> moves to exactly umap-learn's (0.9918 → 0.9924), and HDBSCAN agreement with the digit
> labels moves to umap-learn's level (ARI 0.882 → 0.860, umap-learn 0.859; means over
> seeds 1–30). On upstream's own test datasets, trustworthiness rises a little (blobs
> 0.949 → 0.954, swiss roll 0.9934 → 0.9944; means over seeds 1–10).
>
> The aim is fidelity to umap-learn, not a tuned quality gain: on digits the old SGD gave
> slightly *higher* label agreement than umap-learn does, and on the BERTopic data much
> lower. The series puts both within noise of umap-learn.
>
> **Compatibility.**
>
> - Patches 1–8 can change embeddings for a given seed, as `8d430a8` did (2 only where
>   neighbours tie at `ρ`; 4 only through the spectral initialisation).
> - Patch 1 also changes what `n_neighbors` means; a minor-version bump (0.3.0) would
>   signal it.
> - Disconnected graphs are now laid out per component.
> - The SGD does twice the edge samples, as umap-learn's does: fits take about twice as long
>   (digits 0.67 → 1.31 s per fit; 240 × 384 sentence embeddings 90 → 165 ms).
> - `FittedUmap::transform` is unchanged.
> - Clippy (pedantic, nursery) and rustfmt are clean at every commit, and the full test
>   suite passes after each one.

## Compatibility concerns, and options if upstream prefers the old behaviour

1. **`n_neighbors` changes meaning (patch 1).** This is the one change a caller can't see
   coming from the version number alone. Options:
   - **(a), recommended:** take it as is and release 0.3.0, documenting that
     `n_neighbors(k)` now joins each point to `k − 1` others, as umap-learn's does.
     Defaults then mean the same as in umap-learn (15).
   - **(b)** Keep `n_neighbors` as the number of *other* points and set the bandwidth
     target from `log₂(n_neighbors + 1)`. Graphs then equal umap-learn's at
     `n_neighbors + 1`, existing callers keep their neighbourhood sizes, and the bandwidth
     still changes slightly. The cost is a permanent off-by-one against umap-learn's
     parameter (a default of 15 would equal umap-learn's 16).
   - **(c)** An opt-in builder flag such as `Umap::n_neighbors_includes_self(bool)`,
     defaulting to the old meaning. This is the most compatible option, and needs two
     code paths in graph construction.
2. **Every behavioural patch changes outputs for a fixed seed.** None of the old behaviours
   looks worth keeping behind a flag: the early learning-rate decay, the per-column
   `[-10, 10]` start, the unseparated power iteration, and above all the index-dependent
   repulsion (patch 7) are deviations rather than choices. If upstream wants an escape
   hatch anyway, one switch would be enough, e.g. `Umap::compatibility(Compat::Rune02)`,
   rather than a flag per patch. That doubles the layout code, so I would not propose it
   unprompted.
3. **Runtime.** Patch 7 doubles the SGD's samples:
   - 240 × 384 fit: about 90 → 165 ms;
   - digits: 0.67 → 1.31 s per fit (umap-learn 0.6.0 takes 1.61 s, single-threaded
     when seeded);
   - 20 Newsgroups (18,331 documents) with BERTopic: the whole Rust pipeline goes from
     6.7 to 8.4 s.

   This is umap-learn's own amount of work. An opt-in "fast" mode sampling each edge once
   would be possible, but it is what the series removes.
4. **Disconnected graphs (patch 6).** These used to fall back to random initialisation and
   are now laid out component by component, as umap-learn does. Anyone relying on the
   fallback sees different layouts.
5. **Spectral solver limits (patch 6).**
   - umap-learn switches to LOBPCG above 2,000,000 vertices; the port always uses Lanczos.
   - The Lanczos basis is capped at 100 vectors (scipy: `max(2k + 1, √n)`), so on huge
     graphs it may need more restarts.
   - Graphs of up to 48 vertices are solved densely.
6. **Supervised mode.** rune-umap's label graph (a kNN graph within each class, merged by
   fuzzy union) is its own design, not umap-learn's categorical intersection. The series
   leaves it alone: it still uses `n_neighbors` same-class points.
7. **Transform is untouched.** `FittedUmap::transform` keeps its own smoothing (no column
   skip, no floor), its old learning-rate schedule, its own negative sampling and its `1/d`
   initial weights.
   - umap-learn's transform shares the fit's smoothing and schedule, and initialises from
     membership-weighted neighbours.
   - bertopic-rs has its own port of that (`crates/bertopic-reduce/src/transform.rs`). It
     was not validated against upstream's transform API, so it is left for a follow-up
     rather than added here.
8. **What still differs from umap-learn.**
   - Random streams: one xorshift generator, where umap-learn uses NumPy's plus one per
     vertex.
   - Arithmetic: f64 here, f32 in umap-learn's layout.

   So outputs agree in distribution, not bit for bit. NN-Descent is rune-umap's own; only
   exact kNN was compared.
9. **Patch 9 is optional.** It adds two public methods. Upstream may prefer them
   `#[doc(hidden)]`, behind a feature, or not at all. Nothing earlier depends on it.

## Verification

Per patch, applying the files with `git am` to a fresh worktree of master `2f4dd83`
(`tools/apply_and_check.sh`). Each step ran `cargo fmt --check`, `cargo clippy
--all-targets --all-features -- -D warnings` under upstream's workspace lints, and
`cargo test -p rune-umap --all-features`, on upstream's pinned toolchain (1.99.1):

| After | fmt | clippy | unit tests | `tests/quality.rs` | doctests |
|---|---|---|---|---|---|
| master `2f4dd83` | clean | clean | 32 pass | 11 pass | 35 pass |
| 1 | clean | clean | 34 pass | 11 pass | 35 pass |
| 2 | clean | clean | 35 pass | 11 pass | 35 pass |
| 3 | clean | clean | 36 pass | 11 pass | 35 pass |
| 4 | clean | clean | 37 pass | 11 pass | 35 pass |
| 5 | clean | clean | 40 pass | 11 pass | 35 pass |
| 6 | clean | clean | 47 pass | 11 pass | 35 pass |
| 7 | clean | clean | 48 pass | 11 pass | 35 pass |
| 8 | clean | clean | 49 pass | 11 pass | 35 pass |
| 9 | clean | clean | 50 pass | 11 pass | 37 pass |

- **Tests updated on purpose:**
  - `spectral_init_on_ring_is_not_alternating` now asks for `n_neighbors(3)`: two
    neighbours per point, which was `n_neighbors(2)` before patch 1.
  - The two power-iteration tests in `layout.rs`
    (`spectral_init_picks_positive_eigenvalues_on_ring`/`_grid`) move to `spectral.rs` in
    patch 6 and pass against the new solver.
  - Nothing in `tests/quality.rs` or the doctests needed changing.
- **Docs:** `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps` is clean, with and without
  `--document-private-items`.
- **MSRV:** under Rust 1.88, the end of the series builds and passes the whole suite
  (`cargo +1.88 test -p rune-umap --all-features`: 50, 11 and 37 tests).
- **Bit-identity with the vendored copy** (`tools/equiv`):
  - Compared: graph (`try_graph`), initial layout, fit and transform at the end of the
    series, against the vendored copy at bertopic-rs `e446a84`.
  - Inputs: six datasets (blobs, swiss roll, two far-apart blobs, eleven isolated pairs, a
    600-point set that takes the Lanczos path, 200 × 50 noise) × five parameter sets (all
    four metrics, both initialisations, exact and NN-Descent kNN, 8 to 500 epochs, 2 to 5
    components), plus supervised and semi-supervised fits on the labelled sets.
  - Result: all 30 configurations identical to the bit.
  - Code: the same as the vendored copy apart from the helpers the patches extract
    (`prune`, `learning_rate`, `both_directions`, `negatives_due`), the scaling functions
    living in `layout.rs` rather than `spectral.rs`, docs, tests, and lint attributes.
- **Test constants from umap-learn itself** (`tools/umap_learn_reference.py`):
  - `graph_matches_umap_learn` (patch 1) compares with `fuzzy_simplicial_set` on ten points
    (weights within 1e-6).
  - `bandwidth_is_floored_as_in_umap_learn` (patch 2) compares with `smooth_knn_dist`.

## Numbers

### Upstream's own test datasets (`tests/quality.rs` parameters, seeds 1–10)

Trustworthiness (k = 10), mean and minimum over the seeds:

| After | blobs 3 × 40 × 8 | swiss roll 300 |
|---|---|---|
| master | 0.9489 (min 0.9417) | 0.9934 (min 0.9927) |
| 1 | 0.9491 (0.9455) | 0.9932 (0.9923) |
| 2 | 0.9491 (0.9455) | 0.9932 (0.9923) |
| 3 | 0.9471 (0.9440) | 0.9932 (0.9921) |
| 4 | 0.9471 (0.9440) | 0.9930 (0.9915) |
| 5 | 0.9477 (0.9408) | 0.9931 (0.9916) |
| 6 | 0.9476 (0.9445) | 0.9931 (0.9919) |
| 7 | 0.9527 (0.9490) | 0.9940 (0.9929) |
| 8, 9 | 0.9537 (0.9503) | 0.9944 (0.9940) |

### scikit-learn's digits (1797 × 64; public, reproducible)

The setup: `n_neighbors=15`, `n_components=5`, `min_dist=0`, Euclidean, 500 epochs (the
BERTopic-style setting). The table scores HDBSCAN(`min_cluster_size=10`) on the embedding
against the digit labels (ARI), alongside trustworthiness (k = 10). umap-learn 0.6.0 runs
with `compatibility_layout=True` on the same data.

Per patch, seeds 1–10:

| After | ARI mean | sd | min | noise share | trustworthiness |
|---|---|---|---|---|---|
| master | 0.885 | 0.029 | 0.818 | 0.7% | 0.9918 |
| 1 | 0.875 | 0.016 | 0.857 | 0.9% | 0.9917 |
| 2 | 0.875 | 0.016 | 0.857 | 0.9% | 0.9917 |
| 3 | 0.880 | 0.025 | 0.827 | 0.9% | 0.9917 |
| 4 | 0.878 | 0.017 | 0.859 | 0.8% | 0.9916 |
| 5 | 0.876 | 0.030 | 0.821 | 1.1% | 0.9917 |
| 6 | 0.887 | 0.017 | 0.861 | 0.6% | 0.9918 |
| 7 | 0.858 | 0.021 | 0.825 | 0.5% | 0.9924 |
| 8, 9 | 0.850 | 0.025 | 0.818 | 0.9% | 0.9924 |
| umap-learn 0.6.0 | 0.860 | 0.020 | 0.823 | 1.2% | 0.9924 |

Seeds 1–30, master against the end of the series:

| | ARI mean | sd | min | noise share | trustworthiness | fit (s) |
|---|---|---|---|---|---|---|
| master | 0.882 | 0.023 | 0.818 | 0.8% | 0.9918 | 0.67 |
| series (after 9) | 0.860 | 0.025 | 0.814 | 0.8% | 0.9924 | 1.31 |
| umap-learn 0.6.0 | 0.859 | 0.022 | 0.818 | 1.1% | 0.9924 | 1.61 |

The fit times were measured one run after another on an Apple-silicon laptop. umap-learn
runs single-threaded when given a seed. Master against the series is 3.5 standard errors
apart on ARI; the series against umap-learn is 0.001 apart.

The SGD patches (7 and 8) move digits' label agreement down to umap-learn's level and its
trustworthiness up to umap-learn's. On the BERTopic data, the same two patches move label
agreement *up* to umap-learn's level. Either way, the series lands within noise of
umap-learn.

### bertopic-rs (240 shared documents; all-MiniLM-L6-v2, 384-d; BERTopic's UMAP settings)

These come from bertopic-rs's parity tests and its `pyref/` scripts, measured on the
vendored copy (bit-identical to the series end). The fixture is not public.

| | upstream 0.2.2 | after patches 1–3 | series | umap-learn 0.6.0 |
|---|---|---|---|---|
| fuzzy graph (after pruning) vs umap-learn's | — | — | identical edges (2169), weights within 4.1e-7 | — |
| initial layout vs scipy's eigenvectors | — | one direction 0.114 rad off, two columns mixed | subspace within 1.3e-4 rad, columns within 7.4e-4 | (scipy: 7.2e-5 from exact) |
| 15-NN overlap with umap-learn's embedding | 0.835 | — | 0.877 | — |
| trustworthiness (k = 15, cosine) | 0.904 | — | 0.910 | 0.912 |
| HDBSCAN ARI vs BERTopic topics, seeds 1–5 | 0.43 | 0.440 | 0.570 | 0.593 |
| HDBSCAN ARI, seeds 1–50 without 42 | — | 0.442 | 0.562 (sd 0.118) | 0.578 (sd 0.082) |
| fit time, 240 × 384 | ~90 ms | ~90 ms | ~165 ms | — |

Seed 42 is left out because umap-learn's seed 42 *is* BERTopic's reference run (ARI 1.0).
Attribution over seeds 1–20 (means):

- with patches 1–3: 0.458;
- adding the initialisation patches (4–6): 0.439, no effect (umap-learn's own random
  initialisation also scores the same as its spectral one);
- adding both-direction sampling (7): 0.550;
- adding the negative-sample schedule (8): 0.593.

On 20 Newsgroups (18,331 documents, BERTopic end to end, seeds 0–2), topic quality was
already within the seed spread with patches 1–3 alone:

- NMI: 0.439 before, 0.434 ± 0.007 after; Python 0.436.
- Outlier share: 36% before, 37% after, which is Python's share.
- Fit: 6.7 s before, 8.4 s after.

## Reproducing

The tools in `tools/`:

- `umap_learn_reference.py` prints umap-learn's graph and bandwidths behind the patch 1
  and 2 test constants.
- `apply_and_check.sh RUNES_CLONE WORKTREE` applies the series to a fresh worktree of
  master and runs `check.sh` after each patch.
- `equiv/` holds the bit-identity check. Edit the two paths in its `Cargo.toml`.
- Digits:
  1. `digits_export.py OUT.csv` exports the data.
  2. `probe/` fits it (`cargo run --release -- DIGITS_CSV OUT_DIR LABEL [LAST_SEED]
     [digits-only]`, with its `Cargo.toml` pointing at a runes checkout); it also scores
     the `tests/quality.rs` datasets.
  3. `digits_umap_learn.py OUT_DIR [LAST_SEED]` writes umap-learn's embeddings.
  4. `digits_score.py OUT_DIR [LAST_SEED]` scores all of them.

  The Python scripts need umap-learn 0.6.0, hdbscan and scikit-learn; bertopic-rs's
  `.venv` has them.

## Not in this series

- **Transform** (concern 7).
- **NN-Descent changes:** none were made or needed.
- **Version bump:** left to the maintainer.
- **What the vendored copy removed** to slim the package (the CLI binary, the tests, the
  `cli` feature): upstream keeps all of it, and the series builds and tests it
  (`--all-features`).
