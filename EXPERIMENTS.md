# Cap or switch? Experiments on top of BlinkMimic (IOTA5201 project)

This branch adds, on top of BlinkMimic commit `d264658`:

| What | Where |
|---|---|
| `--rollout_cap K --cap_mode {scale,drop,switch}`: rollouts whose action gradient exceeds K × the batch median are capped (Trust What Repeats), dropped, or switched to a zeroth-order (antithetic Gaussian, PPO-style) estimate. Off by default: the update path is then unchanged. | `src/blinkmimic/train.py`, `src/blinkmimic/gradcap.py` |
| `--switch_n`, `--switch_sigma`, `--switch_m`: pairs, shift std, and number of largest-gradient rollouts that get an estimate | `train.py` |
| `--noise_ref_ori X`: reference-orientation observation noise (BlinkMimic 0.05; official SuperMimic code 0) | `train.py` |
| `--ckpt_full_at 500,1000,...`: full checkpoints `probe_XXXXXX.pt` for the gradient probe | `train.py` |
| `grad_log.csv` (with `--rollout_cap`): per log interval the median gradient norm, share of rollouts over the cap, their share of the summed norm, kept share, switched share, and cosine / norm of the zeroth-order estimates vs. first order | run directory |
| Gradient probe (E3): first- vs zeroth-order action gradients per start state, redraw test, simulator check | `tools/grad_probe.py` |
| Arms × seeds on several GPUs, each run evaluated right after training | `scripts/run_arms.sh`, `scripts/eval_run.sh` |
| One zip per machine with the small result files (no checkpoints or data) and the code state that produced them | `tools/package_results.py` |
| Step-by-step instructions for the two GPU machines (for a coding agent or a person) | `handoff/MACHINE_A.md`, `handoff/MACHINE_B.md` |
| Fallback preset without the update CUDA graphs: `PRESET_NAME=main_nograph` | `scripts/presets.sh`, `scripts/train.sh` |
| CPU tests of the gradient maths | `tests/test_gradcap.py` |
| `--rollout_cap` runs: no donated buffers and compile-cache entries of their own, so that their two backward passes are safe whatever ran before on the machine; tested with fresh processes on a shared cache | `gradcap.two_pass_backward_compile`, `tests/test_compile_cache.py` |

## 0. Setup check (once)

```bash
git rev-parse --short HEAD          # d264658 before the patch
git apply --check cap_switch.patch && git apply cap_switch.patch
uv sync && tools/download_data.sh && ls data/lafan1_g1 | wc -l   # 40
uv run python tools/test_env.py
PYTHONPATH=src uv run python tests/test_gradcap.py              # 6 x ok
PYTHONPATH=src uv run python tests/test_compile_cache.py        # 3 x ok, 1 x info (the error it prevents)
```

## 1. Smoke test (~10 min, one GPU)

```bash
for m in scale drop switch; do
  bash scripts/train.sh logs/smoke_$m --seed 0 --rollout_cap 10 --cap_mode $m --iterations 200 --ckpt_full_at 200
done
tail -3 logs/smoke_*/grad_log.csv     # frac_over ~ 0.01, share_over ~ 0.1-0.3; switch: frac_switched > 0
PYTHONPATH=src uv run python tools/grad_probe.py --ckpt logs/smoke_switch/probe_000200.pt \
  --out results/smoke_probe.csv --candidates 2048 --per_band 40 --zo_n 64,256
```

Look for `cuda_graph: captured policy_update` in `logs/smoke_*/stdout.log` and, from the probe, a state round-trip
error near 1e-5 or below. If a run fails at the capture, use `PRESET_NAME=main_nograph` for **every** arm
(same updates; compare by iterations).

## 2. Experiments

```bash
# E1 (BlinkMimic reproduction) = arm "main", seeds 0-2; E4 = all arms, seeds 0-4; full checkpoints for E3
GPUS="0 1" EXTRA="--ckpt_full_at 500,1000,2000,3500" bash scripts/run_arms.sh logs/e4
for d in logs/e4/*_s*; do uv run python tools/eval_batch.py --run_dir $d --group 18 --reps 4; done
uv run python tools/time_to_target.py logs/e4/main_s*        # and the other arms

# E2 (SuperMimic paper configuration, official-code noise)
PYTHONPATH=src uv run python -m blinkmimic.train --log_dir logs/e2/sm_s0 --seed 0 \
  --wm_only_iters 0 --noise_ref_ori 0 --iterations 18000 --ckpt_every 500 --ckpt_full_at 2000,6000,12000,18000

# E3 (gradient probe), per full checkpoint
PYTHONPATH=src uv run python tools/grad_probe.py --ckpt logs/e4/main_s0/probe_001000.pt --out results/e3/main_s0_1000.csv
```

Fixed before E4 (PLAN.md §9): K = 10, `--switch_n 256`, `--switch_sigma 0.05` (TWR's perturbation size, half the
exploration noise); E3 reports σ = 0.1 and N = 64 / 1024 as sensitivity checks only.

## Two machines

The GPU machines pull this branch read-only and return results as a zip (`tools/package_results.py <TAG>`), never by
pushing. Round 1: machine B ran E4 seeds 1 and 3, the probe of `main_s1` and E2 seeds 1 and 2. Round 2
(`handoff/MACHINE_A.md`, `handoff/MACHINE_B.md`): machine A runs E4 seeds 0 and 2 and the probe of `main_s0`; machine B
runs E4 seed 4 and E2 seed 0.
