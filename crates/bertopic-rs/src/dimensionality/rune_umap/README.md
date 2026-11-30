# Vendored rune-umap

A copy of [rune-umap](https://crates.io/crates/rune-umap) 0.2.2 (repository
https://github.com/alexile/runes, MIT), with changes so that its graph and
transform follow umap-learn 0.6.0's legacy (`compatibility_layout=True`)
pipeline, which is the one BERTopic's reference fixtures use.

The upstream package declares `license = "MIT"` but ships no LICENSE file; the
LICENSE here is the standard MIT text with the copyright holder taken from the
crate's `authors` field. Check it against the upstream repository before any
public release.

Changes are listed in `CHANGES.md`. The tests, binary and `cli` feature are not
vendored.

It is a private module of bertopic-rs (`bertopic::dimensionality`'s `Umap` wraps it),
built with the `umap` feature, rather than a crate of its own, because a published crate
cannot depend on an unpublished one. Upstream's `src/lib.rs` is `mod.rs` here and the
other files keep their names. The upstream manifest is gone: the package was
`rune-umap` 0.2.2 (edition 2024, Rust 1.88, `license = "MIT"`), and its dependencies
(`rayon`, `rune-ml-core` with its `rayon` feature, `thiserror`) are bertopic-rs's, under
the `umap` feature. Change 11 in `CHANGES.md` lists what folding it in changed.
