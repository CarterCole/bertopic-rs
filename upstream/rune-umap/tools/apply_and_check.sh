#!/bin/zsh
# Applies the series file by file to a fresh worktree of alexile/runes master and runs
# check.sh after each patch.  Usage: apply_and_check.sh RUNES_CLONE WORKTREE_DIR
set -u
here=${0:A:h}
git -C "$1" worktree add -q --detach "$2" master || exit 2
cd "$2"
echo "== base $(git log --oneline -1 | cut -c1-60)"
"$here/check.sh" "$2"
for p in "$here"/../0*.patch; do
  if git am -q --keep-cr "$p"; then echo "== applied ${p:t}"; else echo "== FAILED TO APPLY ${p:t}"; git am --abort; exit 1; fi
  "$here/check.sh" "$2"
done
RUSTDOCFLAGS="-D warnings" cargo doc -q -p rune-umap --no-deps && echo "doc: clean"
