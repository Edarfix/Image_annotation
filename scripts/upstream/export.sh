#!/bin/bash
# Build a filtered snapshot of the repository for the GitLab upstream, without touching the
# working tree or `main`.
#
#   bash scripts/upstream/export.sh [REF]        # default REF = HEAD (committed state only)
#   git remote add upstream <gitlab url>         # once
#   git push upstream upstream-export:main       # then push
#
# The snapshot is the tree of REF minus the paths listed in scripts/upstream/exclude.txt. Each run
# adds ONE commit on the local branch `upstream-export` whose parent is the previous export, so
# the upstream gets a short history of exports (fast-forward pushes) and never the history of
# `main`. Uncommitted changes are never exported: commit first (owner's decision), then export.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
REF=${1:-HEAD}
BRANCH=upstream-export
EXCLUDE=scripts/upstream/exclude.txt
SRC=$(git rev-parse --verify "$REF^{commit}")

TMP_INDEX=$(mktemp "${TMPDIR:-/tmp}/export-index.XXXXXX")
trap 'rm -f "$TMP_INDEX"' EXIT
export GIT_INDEX_FILE=$TMP_INDEX
git read-tree "$SRC"
# Pathspecs of exclude.txt (one per line, # comments) are removed from the temporary index only.
grep -vE '^\s*(#|$)' "$EXCLUDE" | while read -r spec; do
  git rm -r -q --cached --ignore-unmatch -- "$spec"
done
TREE=$(git write-tree)
unset GIT_INDEX_FILE

PARENT=$(git rev-parse -q --verify "refs/heads/$BRANCH" || true)
if [ -n "$PARENT" ] && [ "$(git rev-parse "$PARENT^{tree}")" = "$TREE" ]; then
  echo "unchanged: $BRANCH already holds this tree ($PARENT)"
  exit 0
fi
MSG="export of $(git rev-parse --short "$SRC") ($(git log -1 --format=%cs "$SRC")): $(git log -1 --format=%s "$SRC")"
COMMIT=$(git commit-tree "$TREE" ${PARENT:+-p "$PARENT"} -m "$MSG")
git update-ref "refs/heads/$BRANCH" "$COMMIT"

echo "$BRANCH -> $(git rev-parse --short "$COMMIT")  ($MSG)"
echo "files: $(git ls-tree -r --name-only "$COMMIT" | wc -l) of $(git ls-tree -r --name-only "$SRC" | wc -l)"
echo "excluded paths present in $REF:"
git diff --stat=200 --diff-filter=D "$SRC" "$COMMIT" | tail -n 1
echo "push with: git push upstream $BRANCH:main"
