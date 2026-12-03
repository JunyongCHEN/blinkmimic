#!/bin/bash
# Evaluate every checkpoint of one run on all clips with 4 replicas (tools/eval_batch.py) -> <run>/eval_r4.csv, then
# the time to target -> <run>/time_to_target.txt. Run on an otherwise idle GPU.
# Layout "blink" (default; the released 3500-iteration recipe): iterations < 1000 in one batch, >= 1000 in another, as
# scripts/reproduce.sh evaluates the reported runs. Layout "flat": batches of 18 checkpoints (e.g. the SuperMimic config).
# Usage: bash scripts/eval_run.sh <run_dir> [blink|flat]   Python: $PYTHON (default "uv run python").
set -eu -o pipefail
cd "$(dirname "$0")/.."
R=$(cd "${1:?usage: bash scripts/eval_run.sh <run_dir> [blink|flat]}" && pwd)
LAYOUT=${2:-blink}
PY=${PYTHON:-uv run python}
ls "$R"/ckpt_*.pt > /dev/null
if [ "$LAYOUT" = flat ]; then
  rm -f "$R/eval_r4.csv" # eval_batch appends: a re-run must not duplicate rows
  PYTHONPATH=src $PY -u tools/eval_batch.py --run_dir "$R" --group 18 --reps 4
else
  for part in early main; do
    D=$R/eval_$part
    rm -rf "$D" && mkdir -p "$D" && cp "$R/args.json" "$D/"
    for c in "$R"/ckpt_*.pt; do
      i=$(basename "$c" .pt) && i=$((10#${i#ckpt_}))
      if { [ $part = early ] && [ $i -lt 1000 ]; } || { [ $part = main ] && [ $i -ge 1000 ]; }; then ln -s "$c" "$D/"; fi
    done
    G=$([ $part = early ] && echo 9 || echo 26)
    ls "$D"/ckpt_*.pt > /dev/null 2>&1 && PYTHONPATH=src $PY -u tools/eval_batch.py --run_dir "$D" --group $G --reps 4
  done
  { head -n 1 "$R/eval_early/eval_r4.csv"; tail -q -n +2 "$R/eval_early/eval_r4.csv" "$R/eval_main/eval_r4.csv"; } > "$R/eval_r4.csv"
fi
$PY tools/time_to_target.py "$R" | tee "$R/time_to_target.txt"
