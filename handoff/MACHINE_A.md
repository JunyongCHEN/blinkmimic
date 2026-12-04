# Handoff for the Cursor agent on machine A

You run experiments for a course project (IOTA5201, HKUST-GZ: "Cap or switch? First- vs zeroth-order world-model
policy gradients", built on BlinkMimic). The code is finished and tested on CPU; your job is to run it on this
machine's GPU, check each step, and send the results back. Machine B runs a different share of the same
experiments from its own copy of these instructions. Background: `EXPERIMENTS.md` (read it once); do not change the plan.

## Rules (read first)
1. **Do not edit** anything under `src/`, `tools/`, `scripts/`, `tests/`, and do not change any flag, seed, iteration
   count or setting below. If something fails: stop, write the exact error into `STATUS_A.md`, push (step R), and
   ask the human. Do not try to fix the research code yourself.
2. **One GPU job at a time** (training, evaluation and the probe all use the GPU). Before starting a job,
   `nvidia-smi` must show no other python process. Running two jobs on one GPU can crash training.
3. **Long jobs run in the background** with `nohup ... &` and a log file. Never block your terminal for more than a few
   minutes; check progress with `tail` / `cat` on the log.
4. **Push only with** `bash scripts/collect_results.sh A mine`. Never push to `cap-switch` or `main`, never
   `git add` anything yourself, never commit `data/`, `*.pt` or `.venv/`.
5. Keep `STATUS_A.md` in the repository root: append one line per action (time, step, command, outcome, key
   numbers). It is pushed with the results, so the human can follow from elsewhere.
6. If a session ends early, the next one continues from the first step whose "Done when" is not yet true.

## Step 0: environment (5 min)
```bash
git remote -v | grep mine                                   # the human's repository
git branch --show-current                                   # cap-switch
git merge-base --is-ancestor 052921c HEAD && echo "code ok" # must print "code ok" (the fixed code, 052921c, or newer)
nvidia-smi                                                  # an RTX 5090, driver >= 570, no other jobs
ls data/lafan1_g1 | wc -l                                   # 40
uv run python tools/test_env.py                             # "roundtrip" errors far below 1e-3, rewards printed, no Traceback
PYTHONPATH=src uv run python tests/test_gradcap.py          # 6 lines starting "ok"
```
**Done when** every line gives the expected output. `data/` missing: ask the human (or `tools/download_data.sh`, which
needs huggingface.co and fails silently: check the 40 again).

## Step 1: smoke test (about 15 min)
```bash
rm -rf logs/smoke results/smoke; mkdir -p logs/smoke results/smoke   # a re-run starts clean
for m in scale drop switch; do
  bash scripts/train.sh logs/smoke/$m --seed 0 --rollout_cap 10 --cap_mode $m --iterations 200 --ckpt_full_at 200 > /dev/null 2>&1
done
grep -h "cuda_graph: captured\|Traceback\|Error" logs/smoke/*/stdout.log
tail -n 2 logs/smoke/*/grad_log.csv
PYTHONPATH=src uv run python tools/grad_probe.py --ckpt logs/smoke/switch/probe_000200.pt \
  --out results/smoke/probe.csv --candidates 2048 --per_band 40 --zo_n 64,256 --lead 20 > results/smoke/probe.log 2>&1
grep "round-trip\|band sizes\|wrote\|Traceback" results/smoke/probe.log
```
**Done when**
- each `logs/smoke/*/stdout.log` contains `cuda_graph: captured policy_update` and no Traceback;
- each `grad_log.csv` has rows whose numbers are finite (no `nan`/`inf`); write the last row of each into the status
  (an early policy may have few or no rollouts over the cap, so `frac_over` and `frac_switched` may be 0 here);
- the probe printed a state round-trip with all errors below 1e-3, the band sizes, and `wrote results/smoke/probe.csv`.

Record the grad_log rows and the probe lines in `STATUS_A.md`, then push (step R).
**If a run fails at a CUDA graph capture** (error mentions graph/capture): STOP and ask the human. The fallback
(`PRESET_NAME=main_nograph`) must then be used by both machines for every run, so the human decides.

## Step 2: training arms, E1 + E4 (about 3 h)
```bash
nohup env GPUS=0 SEEDS="0 2 4" EXTRA="--ckpt_full_at 500,1000,2000,3500" bash scripts/run_arms.sh logs/e4 > logs/e4_runner_A.log 2>&1 &
```
12 runs: arms main, cap, drop, switch for seeds 0, 2 and 4. Each trains about 8 min (switch about 15-20 min) and is then
evaluated on the same GPU (about 5 min). Progress: `cat logs/e4_runner_A.log`. Push after every few finished runs (step R).
**Done when** the runner log ends with `all runs finished` and every `logs/e4/<arm>_s<seed>/` of this machine has
`time_to_target.txt`. A `FAILED` or `EVAL FAILED` line: run the same command once more (it redoes only what is
missing); if it fails again, stop and report.

## Step 3: gradient probe, E3 (about 1 h)
```bash
mkdir -p results/e3
nohup bash -c 'for it in 000500 001000 002000 003500; do
  PYTHONPATH=src uv run python tools/grad_probe.py --ckpt logs/e4/main_s0/probe_$it.pt \
    --out results/e3/main_s0_$it.csv > results/e3/main_s0_$it.log 2>&1
done' > /dev/null 2>&1 &
```
**Done when** `results/e3/` has 4 `.csv` and 4 `.json` files (each log ends with `wrote ...`). Push (step R).
Out of memory: add `--envs 2048 --zo_chunk 16384 --fo_chunk 256` to the command.

## Step 4: SuperMimic configuration, E2 (about 1.5-2 h)
```bash
nohup bash -c 'for s in 0; do
  d=logs/e2/sm_s$s
  [ -f $d/time_to_target.txt ] && continue                   # done
  if [ ! -f $d/ckpt_018000.pt ]; then                         # not trained to the end: start over, old folder kept aside
    [ -e $d ] && mv $d $d.failed.$(date +%s)
    PRESET_NAME=supermimic bash scripts/train.sh $d --seed $s --wm_only_iters 0 --noise_ref_ori 0 \
      --iterations 18000 --ckpt_every 500 --ckpt_minutes 0 --ckpt_full_at 2000,6000,12000,18000 > /dev/null 2>&1
  fi
  bash scripts/eval_run.sh $d flat > $d.eval.log 2>&1
done' > /dev/null 2>&1 &
```
Progress: `tail -n 2 logs/e2/sm_s*/stdout.log` (a line every 50 iterations). Push every hour or so (step R).
**Done when** each `logs/e2/sm_s<seed>/` has `ckpt_018000.pt` and `time_to_target.txt` (`last.pt` alone is not enough:
without `--ckpt_light` it is rewritten at every checkpoint). An interrupted step: run the same block again. Push (step R).

## Step R: push results (any time, safe while jobs run)
```bash
bash scripts/collect_results.sh A mine
```
It pushes only small text files (CSV, JSON, logs) to the branch `results-A`. If the commit fails with
"Please tell me who you are", ask the human for the name and e-mail to use (their GitHub noreply address) and set
them for this repository only: `git config user.name "..."; git config user.email "..."`.

## Finish
Final push (step R), then tell the human: "Machine A finished; results are on branch results-A", with the
`time_to_target.txt` lines of each run and any problems.
