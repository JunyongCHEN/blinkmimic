"""The two backward passes of train.py --rollout_cap (capped_backward) through torch.compile, with the on-disk compile
cache shared between runs (blinkmimic.gradcap.two_pass_backward_compile). Each case starts fresh Python processes on
one new temporary cache directory, like successive training runs on one machine; the machine's own cache is not
touched. Uses the GPU if there is one (the training stack), else the CPU (then a C++ compiler is needed).

Run: PYTHONPATH=src python tests/test_compile_cache.py   (a few minutes; 3 lines starting "ok", each after the
     runs it checked, then one "info" line: what a capped run without the settings does after a main run, the error of
     round 2 on machine A)"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOL = 1e-3  # relative to the largest gradient entry; a wrong second pass is off by order 1

# one training run in miniature: "main" does one backward pass, "capped" the two of capped_backward
CHILD = r"""
import sys

import torch

from blinkmimic import gradcap

mode, settings = sys.argv[1], sys.argv[2] == "1"
if settings:
    gradcap.two_pass_backward_compile()
dev = "cuda" if torch.cuda.is_available() else "cpu"


def f(x, W1, W2):  # like reward_term: saves intermediates that are neither its inputs nor its outputs
    t = torch.tanh(x @ W1)
    y = t @ W2
    return (y * y).sum(-1)


gen = torch.Generator().manual_seed(0)
X, A1, A2 = torch.randn(512, 64, generator=gen), torch.randn(64, 256, generator=gen) / 8, torch.randn(256, 128, generator=gen) / 16
c = torch.rand(512, generator=gen)
X, A1, A2, c = (v.to(dev) for v in (X, A1, A2, c))


def grads(fn):
    x, W1, W2 = (v.clone().requires_grad_(True) for v in (X, A1, A2))
    J = fn(x, W1, W2)
    if mode == "main":
        (c * J).sum().backward()
        return [W1.grad]
    (gx,) = torch.autograd.grad(J.sum(), x, retain_graph=True)  # pass 1: the action gradients
    (c * J).sum().backward()  # pass 2: the weighted objective, through the same saved tensors
    return [gx, W1.grad]


ref = grads(f)  # eager
try:
    out = grads(torch.compile(f))
except RuntimeError as e:
    print("RuntimeError: " + str(e).splitlines()[0])
    sys.exit(3)
from torch._dynamo.utils import counters

err = max(((r - o).abs().max() / r.abs().max()).item() for r, o in zip(ref, out))
print(f"{err:.3e} {counters['inductor']['fxgraph_cache_hit']} {dev}")
"""


def run(cache: str, mode: str, settings: bool):
    """One process: (error message or None, relative error of the compiled gradients, kernel-cache hits, device)."""
    path = os.path.join(REPO, "src")
    if os.environ.get("PYTHONPATH"):
        path += os.pathsep + os.environ["PYTHONPATH"]
    env = dict(os.environ, TORCHINDUCTOR_CACHE_DIR=cache, PYTHONPATH=path)
    p = subprocess.run([sys.executable, "-c", CHILD, mode, "1" if settings else "0"], env=env, capture_output=True,
                       text=True)  # fmt: skip
    lines = p.stdout.strip().splitlines()
    if p.returncode == 3 and lines:
        return lines[-1], None, None, None
    assert p.returncode == 0 and lines, f"{mode} run failed (exit {p.returncode}):\n{p.stdout}\n{p.stderr[-4000:]}"
    err, hits, dev = lines[-1].split()
    return None, float(err), int(hits), dev


def check(name: str, cache: str, mode: str, settings: bool):
    msg, err, hits, dev = run(cache, mode, settings)
    assert msg is None, f"{name}: {msg}"
    assert err < TOL, f"{name}: compiled gradients off by {err:.1e} (relative)"
    print(f"    {name} ({dev}): relative error {err:.1e}, kernel-cache hits {hits}", flush=True)


def test_capped_after_main_with_the_settings():
    """Machine A in round 2: a main run fills the cache, then capped runs (cold, then warm from their own entries),
    then main again."""
    with tempfile.TemporaryDirectory() as cache:
        check("main", cache, "main", False)
        check("capped after main", cache, "capped", True)
        check("capped again", cache, "capped", True)
        check("main after capped", cache, "main", False)


def test_capped_first_with_the_settings():
    """A machine whose first compiled run is capped (machine B in round 1, now with the settings)."""
    with tempfile.TemporaryDirectory() as cache:
        check("capped", cache, "capped", True)
        check("main after capped", cache, "main", False)


def test_main_unchanged():
    """Without --rollout_cap nothing changes: two main runs on one cache."""
    with tempfile.TemporaryDirectory() as cache:
        check("main", cache, "main", False)
        check("main again", cache, "main", False)


def info_capped_after_main_without_the_settings() -> str:
    with tempfile.TemporaryDirectory() as cache:
        check("main", cache, "main", False)
        msg, err, _, _ = run(cache, "capped", False)
    return msg if msg else f"no error, relative error {err:.1e}"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}", flush=True)
    print(f"info  capped after main without the settings: {info_capped_after_main_without_the_settings()}")
