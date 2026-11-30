#!/bin/zsh
# fmt, clippy (upstream's lint policy, warnings denied) and the full rune-umap test suite,
# in the alexile/runes checkout given as $1.
cd "$1" || exit 2
cargo fmt -p rune-umap --check >/dev/null 2>&1 && echo "fmt: clean" || echo "fmt: DIFF"
if cargo clippy -p rune-umap --all-targets --all-features -- -D warnings >/tmp/clippy.$$ 2>&1; then echo "clippy: clean"; else echo "clippy: FAIL"; grep -E '^(warning|error)' -A6 /tmp/clippy.$$ | head -60; fi
rm -f /tmp/clippy.$$
cargo test -p rune-umap --all-features 2>&1 | grep -E '^test result|FAILED|panicked|^error' | sed 's/finished in.*//'
