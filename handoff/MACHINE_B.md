# Handoff for the Cursor agent on machine B (round 2)

You run experiments for a course project (IOTA5201, HKUST-GZ: "Cap or switch? First- vs zeroth-order world-model
policy gradients", built on BlinkMimic). Your job: update the code, run the steps below on this machine's GPU, check
each step, and package the results as a zip for the human. Machine A runs a different share at the same time.
Background: `EXPERIMENTS.md` (read it once); do not change the plan.

Round 1 on this machine finished E4 seeds 1 and 3, the probe of main_s1 and E2 seeds 1 and 2; keep all of
`logs/` and `results/`. In round 1 the code was changed here (`J` -> `J_b` in `policy_update`); the shared code now
contains an equivalent fix, so step 0 records the local change and then switches to the shared code.

## Rules (read first)
1. **Do not edit** anything under `src/`, `tools/`, `scripts/`, `tests/`, and do not change any flag, seed, iteration
   count or setting below. If something fails: stop, write the exact error into `STATUS_B.md`, package (step P), and
   ask the human. Do not fix the research code yourself.
2. **No pushes.** This machine cannot write to GitHub: never `git push` or `git commit`. The only git commands you run
   are those of step 0. Results go back as a zip (step P), which the human copies.
3. **One GPU job at a time, and nothing else on the GPU.** Before each step, `nvidia-smi` must work and list no other
   process. If another process uses the GPU (round 1: an ollama server caused out-of-memory), ask the human; do not
   stop other processes yourself.
4. **Long jobs run in the background** with `nohup ... &`; check progress with `cat` / `tail` on their logs.
5. Keep appending to `STATUS_B.md` in the repository root: one line per action (time, step, command, outcome, key
   numbers).
6. If a session ends early, continue from the first step whose "Done when" is not yet true.

## Step 0: update the code and check (10 min)
```bash
mkdir -p results
git diff 2d4142d > results/round1_code_vs_2d4142d_B.diff  # records the round-1 code change (expected: the J -> J_b rename)
git stash                                                 # sets the local change aside (kept in the stash)
git fetch mine                                            # read-only
git checkout -B cap-switch mine/cap-switch                # the current code
git merge-base --is-ancestor 052921c HEAD && echo "code ok"   # must print "code ok"
git status --porcelain --untracked-files=no               # must print nothing
nvidia-smi                                                # an RTX 5090, no other process; not "Driver/library version mismatch"
uv run python tools/test_env.py                           # "roundtrip" errors far below 1e-3, rewards printed, no Traceback
PYTHONPATH=src uv run python tests/test_gradcap.py        # 6 lines starting "ok"
```
**Done when** every line gives the expected output. At the end of round 1, `nvidia-smi` reported "Driver/library
version mismatch" (a driver update was installed while the machine was running): if it still does, the machine needs a
reboot; stop and ask the human.

## Step 1: training arms, seed 4 (about 1.5 h)
```bash
nohup env GPUS=0 SEEDS="4" EXTRA="--ckpt_full_at 500,1000,2000,3500" bash scripts/run_arms.sh logs/e4 > logs/e4_runner_B_round2.log 2>&1 &
```
4 runs: arms main, cap, drop, switch for seed 4 (the round-1 runs of seeds 1 and 3 are left as they are). Each
trains about 8 min (switch about 15 min) and is then evaluated (about 14 min). Progress: `cat logs/e4_runner_B_round2.log`.
**Done when** the runner log ends with `all runs finished` and all 4 folders `logs/e4/{main,cap,drop,switch}_s4/` have
`time_to_target.txt`. A `FAILED` or `EVAL FAILED` line: run the same command once more (it redoes only what is
missing); if it fails again, stop and ask.

## Step 2: SuperMimic configuration, E2 seed 0 (about 2.5 h)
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
done' > logs/e2_nohup_B_round2.log 2>&1 &
```
Progress: `tail -n 2 logs/e2/sm_s0/stdout.log` (a line every 50 iterations).
**Done when** `logs/e2/sm_s0/` has `ckpt_018000.pt` and `time_to_target.txt`. An interrupted step: run the same block
again.

## Step P: package the results (at the end; also whenever the human asks)
```bash
uv run python tools/package_results.py B
```
It writes `results/package_B_<date-time>.zip` (small text files only: CSV, JSON, logs, the status, and which code
ran; no checkpoints or data) and prints its full path.

## Finish
Package (step P), then tell the human: "Machine B finished", the zip's full path, the `time_to_target.txt` line of
each new run, and any problems.
