# Handoff for the Cursor agent on machine A (round 2)

You run experiments for a course project (IOTA5201, HKUST-GZ: "Cap or switch? First- vs zeroth-order world-model
policy gradients", built on BlinkMimic). Your job: update the code, run the steps below on this machine's GPU, check
each step, and package the results as a zip for the human. Machine B runs a different share at the same time.
Background: `EXPERIMENTS.md` (read it once); do not change the plan.

Round 1 stopped in the smoke test with `UnboundLocalError` (variable `J`). That bug is fixed in the code you get in
step 0.

## Rules (read first)
1. **Do not edit** anything under `src/`, `tools/`, `scripts/`, `tests/`, and do not change any flag, seed, iteration
   count or setting below. If something fails: stop, write the exact error into `STATUS_A.md`, package (step P), and
   ask the human. Do not fix the research code yourself.
2. **No pushes.** This machine cannot write to GitHub: never `git push` or `git commit`. The only git commands you run
   are those of step 0. Results go back as a zip (step P), which the human copies.
3. **One GPU job at a time, and nothing else on the GPU.** Before each step, `nvidia-smi` must work and list no other
   process. If another process uses the GPU (round 1: an ollama server caused out-of-memory), ask the human; do not
   stop other processes yourself.
4. **Long jobs run in the background** with `nohup ... &`; check progress with `cat` / `tail` on their logs.
5. Keep `STATUS_A.md` in the repository root: append one line per action (time, step, command, outcome, key numbers).
6. If a session ends early, continue from the first step whose "Done when" is not yet true.

## Step 0: update the code and check (10 min)
```bash
mkdir -p results
git diff 2d4142d > results/round1_code_vs_2d4142d_A.diff  # what this machine's code differed from the shared version (expected: empty file)
git stash                                                 # "No local changes to save" is fine
git fetch mine                                            # read-only; if there is no remote "mine": git remote add mine https://github.com/JunyongCHEN/blinkmimic.git
git checkout -B cap-switch mine/cap-switch                # the current code
git merge-base --is-ancestor 052921c HEAD && echo "code ok"   # must print "code ok"
git status --porcelain --untracked-files=no               # must print nothing
nvidia-smi                                                # an RTX 5090, no other process; not "Driver/library version mismatch"
uv run python tools/test_env.py                           # "roundtrip" errors far below 1e-3, rewards printed, no Traceback
PYTHONPATH=src uv run python tests/test_gradcap.py        # 6 lines starting "ok"
```
**Done when** every line gives the expected output. If `nvidia-smi` reports "Driver/library version mismatch", the
machine needs a reboot: stop and ask the human.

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
- each `grad_log.csv` has rows whose numbers are finite (no `nan` / `inf`); write the last row of each into the status;
- the probe printed a state round-trip with all errors below 1e-3, the band sizes, and `wrote results/smoke/probe.csv`.

## Step 2: training arms, seeds 0 and 2 (about 3 h)
```bash
nohup env GPUS=0 SEEDS="0 2" EXTRA="--ckpt_full_at 500,1000,2000,3500" bash scripts/run_arms.sh logs/e4 > logs/e4_runner_A.log 2>&1 &
```
8 runs: arms main, cap, drop, switch for seeds 0 and 2. Each trains about 8 min (switch about 15 min) and is then
evaluated on the same GPU (about 14 min). Progress: `cat logs/e4_runner_A.log`.
**Done when** the runner log ends with `all runs finished` and all 8 folders `logs/e4/{main,cap,drop,switch}_s{0,2}/`
have `time_to_target.txt`. A `FAILED` or `EVAL FAILED` line: run the same command once more (it redoes only what is
missing); if it fails again, stop and ask.

## Step 3: gradient probe of main_s0 (about 1 h)
```bash
mkdir -p results/e3
nohup bash -c 'for it in 000500 001000 002000 003500; do
  [ -f results/e3/main_s0_$it.json ] && continue
  PYTHONPATH=src uv run python tools/grad_probe.py --ckpt logs/e4/main_s0/probe_$it.pt \
    --out results/e3/main_s0_$it.csv > results/e3/main_s0_$it.log 2>&1
done' > results/e3/nohup_A.log 2>&1 &
```
**Done when** `results/e3/` has `main_s0_000500`, `_001000`, `_002000` and `_003500`, each as `.csv` and `.json` (each
`.log` ends with `wrote ...`). Out of memory: add `--envs 2048 --zo_chunk 16384 --fo_chunk 256` to the command.

## Step P: package the results (at the end; also whenever the human asks)
```bash
uv run python tools/package_results.py A
```
It writes `results/package_A_<date-time>.zip` (small text files only: CSV, JSON, logs, the status, and which code
ran; no checkpoints or data) and prints its full path.

## Finish
Package (step P), then tell the human: "Machine A finished", the zip's full path, the `time_to_target.txt` line of
each run, and any problems.
