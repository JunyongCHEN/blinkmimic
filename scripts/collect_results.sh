#!/bin/bash
# Push this machine's small result files (never checkpoints or data) to the branch results-<TAG> of a remote, for the
# analysis elsewhere. Safe while training runs: it only reads logs/ and results/ and commits in a separate worktree
# (../blinkmimic-results-<TAG>) on an orphan branch that holds nothing but collected/<TAG>/. Run it as often as you like.
# Usage: bash scripts/collect_results.sh <TAG> [remote]        e.g. bash scripts/collect_results.sh A mine
set -eu -o pipefail
export GIT_TERMINAL_PROMPT=0 # no credentials: fail with an error instead of waiting at a hidden prompt
cd "$(dirname "$0")/.."
TAG=${1:?usage: bash scripts/collect_results.sh <TAG> [remote]}
REMOTE=${2:-mine}
BR=results-$TAG
WT=$(cd .. && pwd)/blinkmimic-$BR
if [ ! -d "$WT" ]; then
  if git fetch -q "$REMOTE" "$BR" 2> /dev/null; then
    git worktree add -q -B "$BR" "$WT" FETCH_HEAD
  else # first push from this machine: an empty orphan branch
    git worktree add -q --detach "$WT"
    git -C "$WT" checkout -q --orphan "$BR"
    git -C "$WT" rm -rfq .
  fi
fi
DEST=$WT/collected/$TAG
mkdir -p "$DEST"
n=0
for root in logs results; do
  [ -d "$root" ] || continue
  while IFS= read -r -d '' f; do
    mkdir -p "$DEST/$(dirname "$f")"
    cp "$f" "$DEST/$f"
    n=$((n + 1))
  done < <(find "$root" -type f \( -name '*.csv' -o -name '*.json' -o -name '*.log' -o -name '*.txt' \) -size -50M -print0)
done
[ -f "STATUS_$TAG.md" ] && cp "STATUS_$TAG.md" "$DEST/STATUS.md"
{
  date '+%F %T %Z'
  echo "code: $(git rev-parse HEAD) $(git status --porcelain --untracked-files=no | wc -l) modified tracked files"
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2> /dev/null || echo "nvidia-smi unavailable"
} > "$DEST/machine.txt"
MB=$(du -sm "$DEST" | cut -f1)
[ "$MB" -le 300 ] || { echo "collected/$TAG is $MB MB (> 300): not pushed; check for unexpected large files" >&2; exit 1; }
git -C "$WT" add -A collected
if git -C "$WT" diff --cached --quiet; then
  echo "no new results since the last push"
else
  git -C "$WT" commit -qm "results $TAG $(date '+%F %H:%M')"
  echo "committed $n files ($MB MB) to $BR"
fi
git -C "$WT" push -q "$REMOTE" "$BR" && echo "pushed $BR to $REMOTE"
