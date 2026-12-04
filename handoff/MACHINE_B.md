# Handoff for the Cursor agent on machine B (round 2b)

You run experiments for a course project (IOTA5201, HKUST-GZ: "Cap or switch? First- vs zeroth-order world-model
policy gradients", built on BlinkMimic). Your job: update the code, run the steps below on this machine's GPU, check
each step, and package the results as a zip for the human. Machine A runs a different share at the same time.
Background: `EXPERIMENTS.md` (read it once); do not change the plan.

Round 1 on this machine finished E4 seeds 1 and 3, the probe of main_s1 and E2 seeds 1 and 2; keep all of
`logs/` and `results/`. In round 1 the code was changed here (`J` -> `J_b` in `policy_update`); the shared code now
contains an equivalent fix, which step 0 of round 2 switched to (that local change is kept in the stash).

Round 2 stopped in step 1: `main_s4` finished, but `cap_s4`, `drop_s4` and `switch_s4` failed in their first policy
update with `RuntimeError: This backward function was compiled with non-empty donated buffers ...`. The cause was not
the code you ran but PyTorch's on-disk compile cache (`/tmp/torchinductor_<user>`, which git does not touch): it held
code that `main_s4` had compiled for one backward pass, and the capped runs, which need two passes through the same
compiled functions, loaded it (in round 1 the capped smoke test compiled first, so this did not happen). The code you
get in step 0 below gives the capped runs compile-cache entries of their own, and a new test checks exactly this case.
`main_s4` is valid and is kept: do not delete any run folder, and do not delete the compile cache.

## Rules (read first)
1. **Do not edit** anything under `src/`, `tools/`, `scripts/`, `tests/`, and do not change any flag, seed, iteration
   count or setting below. If something fails: stop, write the exact error into `STATUS_B.md`, package (step P), and
   ask the human. Do not fix the research code yourself.
2. **No pushes.** This machine cannot write to GitHub: never `git push` or `git commit`. The only git commands you run
   are those of step 0 below. Results go back as a zip (step P), which the human copies.
3. **One GPU job at a time, and nothing else on the GPU.** Before each step, `nvidia-smi` must work and list no other
   process. If another process uses the GPU (round 1: an ollama server caused out-of-memory), ask the human; do not
   stop other processes yourself.
4. **Long jobs run in the background** with `nohup ... &`; check progress with `cat` / `tail` on their logs.
5. Keep appending to `STATUS_B.md` in the repository root: one line per action (time, step, command, outcome, key
   numbers).
6. If a session ends early, continue from the first step whose "Done when" is not yet true.

## Step 0: update the code, check, and compile the capped arms (about 25 min)
Step 0 of round 2 (the record of the round-1 change and the stash) is done; do not repeat its `git diff` or `git stash`.
```bash
git fetch mine                                            # read-only
git checkout -B cap-switch mine/cap-switch                # the fixed code
grep -q two_pass_backward_compile src/blinkmimic/train.py && echo "code ok"   # must print "code ok"
git status --porcelain --untracked-files=no               # must print nothing
nvidia-smi                                                # an RTX 5090, no other process; not "Driver/library version mismatch"
uv run python tools/test_env.py                           # "roundtrip" errors far below 1e-3, rewards printed, no Traceback
PYTHONPATH=src uv run python tests/test_gradcap.py        # 6 lines starting "ok"
PYTHONPATH=src uv run python tests/test_compile_cache.py  # 3 lines starting "ok", then one line starting "info"
rm -rf logs/warmup_r2b; mkdir -p logs/warmup_r2b          # three short capped runs: compile the capped arms first, as in round 1
for m in scale drop switch; do
  bash scripts/train.sh logs/warmup_r2b/$m --seed 0 --rollout_cap 10 --cap_mode $m --iterations 200 > /dev/null 2>&1
done
grep -h "cuda_graph: captured policy_update\|Traceback\|Error" logs/warmup_r2b/*/stdout.log
```
**Done when** every line gives the expected output, and the last command prints three lines
`cuda_graph: captured policy_update ...` and nothing else. `test_compile_cache.py` takes a few minutes and uses its
own temporary cache, not the machine's; its `info` line is expected to name the round-2 error (`RuntimeError: This
backward function was compiled with non-empty donated buffers ...`): write that line into the status. The three short
runs compile the capped arms into their own cache entries, so that the capped runs of step 1 start with compiled code,
as in round 1. If `nvidia-smi` reports "Driver/library version mismatch", the machine needs a reboot: stop and ask
the human.

## Step 1: training arms, seed 4 (about 1.2 h)
```bash
nohup env GPUS=0 SEEDS="4" EXTRA="--ckpt_full_at 500,1000,2000,3500" bash scripts/run_arms.sh logs/e4 > logs/e4_runner_B_round2b.log 2>&1 &
```
4 runs: arms main, cap, drop, switch for seed 4 (the round-1 runs of seeds 1 and 3 are left as they are). `main_s4`
finished in round 2 and is skipped; the capped runs start over (the runner keeps each failed folder aside as
`<folder>.failed.<time>`). Each trains about 8 min (switch about 15 min) and is then evaluated (about 14 min).
Progress: `cat logs/e4_runner_B_round2b.log`.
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
