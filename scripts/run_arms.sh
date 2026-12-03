#!/bin/bash
# Experiment E4: training arms x seeds of the released recipe (scripts/train.sh), one run per GPU at a time (the README:
# train on an otherwise idle GPU). Each GPU takes the next unclaimed run, so slow arms do not hold up a GPU's queue; runs
# are interleaved seed by seed so that every arm has its first seeds early. A finished run (last.pt) is skipped and a
# failed run is retried only by a restart, so the script can simply be run again.
#
# Usage: GPUS="0 1" bash scripts/run_arms.sh logs/e4
#   GPUS        GPU ids (default 0)
#   SEEDS       default "0 1 2 3 4"
#   ARMS        any of main cap drop switch (default all four)
#   K           cap in batch medians (default 10, Trust What Repeats)
#   EXTRA       further train.py flags for every run, e.g. "--ckpt_full_at 500,1000,2000,3500" for tools/grad_probe.py
#   PRESET_NAME main (default) or main_nograph (fallback without the update CUDA graphs, for every arm alike)
#   EVAL        1 (default): after each run, scripts/eval_run.sh on the same GPU (eval_r4.csv, time_to_target.txt)
set -u
cd "$(dirname "$0")/.."
OUT=${1:?usage: GPUS=\"0 1\" bash scripts/run_arms.sh <out_dir>}
read -r -a GPU_LIST <<< "${GPUS:-0}"
SEEDS=${SEEDS:-"0 1 2 3 4"}
ARMS=${ARMS:-"main cap drop switch"}
K=${K:-10}
declare -A FLAGS=(
  [main]=""
  [cap]="--rollout_cap $K"
  [drop]="--rollout_cap $K --cap_mode drop"
  [switch]="--rollout_cap $K --cap_mode switch"
)
JOBS=()
for seed in $SEEDS; do
  for arm in $ARMS; do
    [ -n "${FLAGS[$arm]+x}" ] || { echo "unknown arm $arm"; exit 1; }
    JOBS+=("$arm $seed")
  done
done
mkdir -p "$OUT"
rmdir "$OUT"/*.claim 2> /dev/null || true # claims left by an interrupted or failed earlier invocation

worker() {
  local gpu=$1 arm seed dir
  for job in "${JOBS[@]}"; do
    read -r arm seed <<< "$job"
    dir="$OUT/${arm}_s${seed}"
    if [ -f "$dir/last.pt" ] && { [ "${EVAL:-1}" != 1 ] || [ -f "$dir/time_to_target.txt" ]; }; then continue; fi
    mkdir "$dir.claim" 2> /dev/null || continue # another GPU has it
    if [ ! -f "$dir/last.pt" ]; then
      [ -e "$dir" ] && mv "$dir" "$dir.failed.$(date +%s)" # a broken earlier attempt: kept aside, never appended to
      echo "$(date +%H:%M:%S) [gpu $gpu] start $dir"
      # shellcheck disable=SC2086
      CUDA_VISIBLE_DEVICES=$gpu bash scripts/train.sh "$dir" --seed "$seed" ${FLAGS[$arm]} ${EXTRA:-} > /dev/null 2>&1
      if [ ! -f "$dir/last.pt" ]; then # train.sh pipes through tee, so its exit code does not tell
        echo "$(date +%H:%M:%S) [gpu $gpu] FAILED $dir (see $dir/stdout.log)" # the claim stays: a restart retries
        continue
      fi
      echo "$(date +%H:%M:%S) [gpu $gpu] done  $dir"
    fi
    if [ "${EVAL:-1}" = 1 ]; then
      if CUDA_VISIBLE_DEVICES=$gpu bash scripts/eval_run.sh "$dir" > "$dir/eval_stdout.log" 2>&1; then
        echo "$(date +%H:%M:%S) [gpu $gpu] evaluated $dir"
      else
        echo "$(date +%H:%M:%S) [gpu $gpu] EVAL FAILED $dir (see $dir/eval_stdout.log)"
        continue
      fi
    fi
    rmdir "$dir.claim"
  done
}

for gpu in "${GPU_LIST[@]}"; do
  worker "$gpu" &
done
wait
echo "all runs finished ($OUT)"
