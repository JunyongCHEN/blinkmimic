"""Per-rollout treatment of large world-model action gradients: cap (Trust What Repeats), drop, or switch to a
zeroth-order estimate. Pure torch, no simulator: the trainer (train.py --rollout_cap) and tools/grad_probe.py use it,
and tests/test_gradcap.py checks it on the CPU.

Notation. An imagined rollout b has the SHAC objective J_b (objective.actor_objective). Its action gradient is
g_b = dJ_b / d delta_b, where delta_b (H, A) is an additive shift of the policy's action at every imagined step, the
policy still reacting to the shifted states downstream; G_b = ||g_b|| over all H x A entries. By the chain rule the
BPTT policy gradient is

    dJ_b / dtheta = sum_t (d pi_theta(o_bt) / dtheta)^T g_bt      (o_bt held fixed),

so changing the vector g_b changes only rollout b's contribution. The three treatments of a rollout whose G_b exceeds
k times the batch median ("the tail"):

* scale  - multiply its objective by k * median / G_b, i.e. cap its action gradient at k medians (Trust What Repeats);
* drop   - weight 0;
* switch - replace g_b by an antithetic Gaussian-smoothing (zeroth-order, PPO-style) estimate, capped at the same norm.
"""

from __future__ import annotations

import torch

MODES = ("scale", "drop", "switch")
# columns of the per-update statistics vector (train.py writes their means to grad_log.csv)
STATS = ("G_med", "frac_over", "share_over", "kept_share", "frac_switched", "zo_cos", "zo_norm_rel")


def action_grad_norms(g: torch.Tensor) -> torch.Tensor:
    """G_b for action gradients laid out (H, B, A) as in the trainer."""
    return g.square().sum((0, 2)).sqrt()


def rollout_weights(G: torch.Tensor, k: float, mode: str):
    """Weights w_b of the rollouts' objectives, the cap k * median(G), and the tail mask G_b > cap.

    scale: w_b = min(1, cap / G_b); drop: w_b = 1 below the cap and 0 above; switch: as scale (the trainer then zeroes
    the weight of each switched rollout and adds its zeroth-order term instead). Fixed-size, no host reads."""
    assert mode in MODES, mode
    cap = k * G.median()
    over = G > cap
    if mode == "drop":
        w = (~over).to(G.dtype)
    else:
        w = torch.clamp(cap / G.clamp(min=1e-30), max=1.0)
    return w, cap, over


def cap_norm(v: torch.Tensor, cap: torch.Tensor, dims=(-2, -1)) -> torch.Tensor:
    """v scaled down to norm at most cap (norm over ``dims``)."""
    n = v.square().sum(dims, keepdim=True).sqrt()
    return v * torch.clamp(cap / n.clamp(min=1e-30), max=1.0)


def antithetic_shifts(eps: torch.Tensor, sigma: float) -> torch.Tensor:
    """Action shifts (H, 2Nm, A) for eps (N, m, H, A): batch index (sign, pair, rollout), rollout fastest, + before -."""
    return torch.cat((sigma * eps, -sigma * eps)).flatten(0, 1).transpose(0, 1)


def replicate(x: torch.Tensor, N: int) -> torch.Tensor:
    """Per-rollout tensor x (m, ...) tiled to (2Nm, ...) in the batch order of antithetic_shifts."""
    return x.repeat(2 * N, *([1] * (x.dim() - 1)))


def zo_estimate(J_pm: torch.Tensor, eps: torch.Tensor, sigma: float):
    """Antithetic Gaussian-smoothing estimate of dJ/d delta.

    J_pm (2, N, m): objectives of the rollouts shifted by +sigma * eps and -sigma * eps; eps (N, m, H, A) standard
    normal. Returns the estimate (m, H, A) = mean_i (J+_i - J-_i) / (2 sigma) eps_i, and the per-pair terms (N, m, H, A)
    whose spread gives its variance. Unbiased for the gradient of the Gaussian-smoothed objective
    E_eps J(delta + sigma eps)."""
    d = (J_pm[0] - J_pm[1]) / (2 * sigma)  # (N, m)
    terms = d[..., None, None] * eps
    return terms.mean(0), terms


def zo_mean_variance(terms: torch.Tensor) -> torch.Tensor:
    """Trace of the covariance of the zeroth-order estimate (the mean over its N pairs), per rollout: (m,)."""
    N = terms.shape[0]
    dev = terms - terms.mean(0, keepdim=True)
    return dev.square().sum((0, 2, 3)) / (N - 1) / N


def cosine(a: torch.Tensor, b: torch.Tensor, dims=(-2, -1)) -> torch.Tensor:
    num = (a * b).sum(dims)
    return num / (a.square().sum(dims).sqrt() * b.square().sum(dims).sqrt()).clamp(min=1e-30)


def tail_stats(G, w, cap, over, switched=None, g_fo=None, g_zo=None) -> torch.Tensor:
    """The STATS vector of one update (device tensor, no host reads). With the switch: g_fo, g_zo (m, H, A) of the
    candidate rollouts and ``switched`` (m,) the ones that used g_zo."""
    tot = G.sum().clamp(min=1e-30)
    med = G.median()
    z = torch.zeros((), device=G.device)
    if switched is not None:
        nsw = switched.sum()
        msk = switched.to(G.dtype)
        cos = (cosine(g_fo, g_zo) * msk).sum() / nsw.clamp(min=1)
        rel = ((g_zo.square().sum((-2, -1)).sqrt() / med.clamp(min=1e-30)) * msk).sum() / nsw.clamp(min=1)
        frac_sw = nsw.to(G.dtype) / G.shape[0]
    else:
        cos, rel, frac_sw = z, z, z
    return torch.stack((med, over.to(G.dtype).mean(), (G * over).sum() / tot, (w * G).sum() / tot, frac_sw, cos, rel))
