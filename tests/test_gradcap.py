"""CPU checks of blinkmimic/gradcap.py and of the update rule of train.py --rollout_cap on a toy closed-loop rollout with
the trainer's structure (policy on an observation history, additive action shift, learned-model step, replayable
observation noise, SHAC objective with soft survival and a critic bootstrap).

Run: PYTHONPATH=src python tests/test_gradcap.py   (or pytest tests/test_gradcap.py); needs only torch."""

from __future__ import annotations

import torch
import torch.nn as nn

from blinkmimic import gradcap
from blinkmimic.objective import actor_objective

torch.set_default_dtype(torch.float64)
B, H, A, DS, HIST, DG = 24, 6, 3, 5, 3, 4
DO = DS + A  # observation: state + last action


class Toy:
    def __init__(self, seed=0):
        g = torch.Generator().manual_seed(seed)
        r = lambda *s: torch.randn(*s, generator=g)  # noqa: E731
        self.pi = nn.Sequential(nn.Linear(HIST * DO + DG, 32), nn.Tanh(), nn.Linear(32, A))
        torch.manual_seed(seed)
        for p in self.pi.parameters():
            nn.init.normal_(p, std=0.3)
        self.Ws, self.Wa, self.Wp = 0.5 * r(DS, DS), r(A, DS), 0.3 * r(A, DS)
        self.Wv = r(DS + DG, 1)
        self.target, self.goal = r(H + 1, B, DS), r(H + 1, B, DG)
        self.noise = 0.05
        self.S0, self.o0, self.a0 = r(B, DS), r(B, HIST, DO), 0.1 * r(B, A)

    def policy(self, o_hist, g):
        return self.pi(torch.cat((o_hist.flatten(-2), g), -1))

    def rollout(self, da, U, idx=None, rep=None):
        """J (n,), the policy's inputs per step. da (H, n, A); U (H, n, DO); idx/rep select and tile the start rollouts."""
        pick = lambda x: x if idx is None else rep(x[idx])  # noqa: E731
        S, o_hist, a_prev = pick(self.S0), pick(self.o0), pick(self.a0)
        tgt = [pick(self.target[t]) for t in range(H + 1)]
        gl = [pick(self.goal[t]) for t in range(H + 1)]
        rs, ds, Ois, Gis = [], [], [], []
        for t in range(H):
            Ois.append(o_hist), Gis.append(gl[t])
            a = self.policy(o_hist, gl[t]) + da[t]
            S1 = torch.tanh(S @ self.Ws + a @ self.Wa + a_prev @ self.Wp)
            o1 = torch.cat((S1, a), -1) + U[t] * self.noise
            o_hist = torch.cat((o_hist[:, 1:], o1.unsqueeze(1)), 1)
            rs.append(-0.1 * (S1 - tgt[t + 1]).square().sum(-1) - 0.01 * (a - a_prev).square().sum(-1))
            ds.append(torch.sigmoid(8 * (S1.square().sum(-1) - 3.0)))
            S, a_prev = S1, a
        v = (torch.cat((S, gl[H]), -1) @ self.Wv).squeeze(-1)
        J, _, _ = actor_objective(torch.stack(rs), torch.stack(ds), v, 0.99)
        return J, Ois, Gis


def _setup(seed=0):
    toy = Toy(seed)
    U = 2 * torch.rand(H, B, DO) - 1
    das = torch.zeros(H, B, A, requires_grad=True)
    J, Ois, Gis = toy.rollout(das, U)
    return toy, U, das, J, Ois, Gis


def _grads(loss, params):
    return torch.cat([g.flatten() for g in torch.autograd.grad(loss, params, retain_graph=True)])


def _surrogate(toy, g_act, Ois, Gis, rows):
    """sum_t <g_act_t, pi(o_t)> over ``rows`` with the policy inputs detached (train.py capped_backward, switch)."""
    O = torch.stack([o[rows] for o in Ois]).detach().flatten(0, 1)
    Gl = torch.stack([x[rows] for x in Gis]).detach().flatten(0, 1)
    a_sur = toy.policy(O, Gl).view(H, -1, A)
    return (g_act.transpose(0, 1) * a_sur).sum()


def test_policy_gradient_from_action_gradients_is_bptt():
    """sum_t (d pi(o_t) / d theta)^T g_t with g = dJ/d shift reproduces the BPTT policy gradient exactly."""
    toy, U, das, J, Ois, Gis = _setup()
    params = list(toy.pi.parameters())
    bptt = _grads(J.sum(), params)
    (g_fo,) = torch.autograd.grad(J.sum(), das, retain_graph=True)
    sur = _surrogate(toy, g_fo.transpose(0, 1).detach(), Ois, Gis, torch.arange(B))
    assert torch.allclose(_grads(sur, params), bptt, rtol=1e-9, atol=1e-12)


def test_switch_with_the_first_order_estimate_is_bptt():
    """The switch update with g_zo := g_fo (weights zeroed, surrogate term added) equals plain BPTT."""
    toy, U, das, J, Ois, Gis = _setup(1)
    params = list(toy.pi.parameters())
    bptt = _grads(J.sum(), params)
    (g_fo,) = torch.autograd.grad(J.sum(), das, retain_graph=True)
    G = gradcap.action_grad_norms(g_fo)
    top = torch.topk(G, 5).indices
    sw = torch.tensor([True, False, True, True, False])
    w = torch.ones(B)
    w = w.scatter(0, top, torch.where(sw, torch.zeros_like(w[top]), w[top]))
    g_sw = g_fo[:, top].transpose(0, 1).detach()
    extra = (sw.double()[None, :, None] * g_sw.transpose(0, 1) * _policy_rows(toy, Ois, Gis, top)).sum()
    assert torch.allclose(_grads((w * J).sum() + extra, params), bptt, rtol=1e-9, atol=1e-12)
    _, cap, over = gradcap.rollout_weights(G, 1.2, "switch")  # the statistics of the switch branch: shapes and values
    st = gradcap.tail_stats(G, w, cap, over, sw, g_fo[:, top].transpose(0, 1), g_sw)
    assert st.shape == (len(gradcap.STATS),) and bool(torch.isfinite(st).all())
    assert abs(float(st[4]) - 3 / B) < 1e-12 and abs(float(st[5]) - 1) < 1e-9  # switched share; cosine of equal estimates


def _policy_rows(toy, Ois, Gis, rows):
    O = torch.stack([o[rows] for o in Ois]).detach().flatten(0, 1)
    Gl = torch.stack([x[rows] for x in Gis]).detach().flatten(0, 1)
    return toy.policy(O, Gl).view(H, -1, A)


def test_scale_caps_each_action_gradient_at_k_medians():
    toy, U, das, J, Ois, Gis = _setup(2)
    (g_fo,) = torch.autograd.grad(J.sum(), das, retain_graph=True)
    G = gradcap.action_grad_norms(g_fo)
    k = 1.2
    w, cap, over = gradcap.rollout_weights(G, k, "scale")
    (g_w,) = torch.autograd.grad((w.detach() * J).sum(), das, retain_graph=True)
    assert torch.allclose(gradcap.action_grad_norms(g_w), torch.minimum(G, cap), rtol=1e-9)
    assert over.any() and (~over).any()
    w_d, _, over_d = gradcap.rollout_weights(G, k, "drop")
    assert torch.equal(over_d, over) and torch.equal(w_d, (~over).double())
    st = gradcap.tail_stats(G, w, cap, over)
    assert st.shape == (len(gradcap.STATS),) and 0 < float(st[1]) < 1 and float(st[3]) < 1


def test_zo_batch_order_and_unbiasedness():
    """antithetic_shifts / replicate / zo_estimate recover each rollout's own gradient (linear + quadratic objective:
    the antithetic difference cancels the quadratic part)."""
    torch.manual_seed(3)
    m, N, sig = 4, 20000, 0.1
    c, q = torch.randn(m, H, A), torch.randn(m, H, A)
    eps = torch.randn(N, m, H, A)
    shifts = gradcap.antithetic_shifts(eps, sig)  # (H, 2Nm, A)
    rows = gradcap.replicate(torch.arange(m), N)  # the rollout of each batch entry
    d = shifts.transpose(0, 1)  # (2Nm, H, A)
    Jb = (c[rows] * d).sum((-2, -1)) + 0.5 * (q[rows] * d * d).sum((-2, -1))
    g_hat, terms = gradcap.zo_estimate(Jb.view(2, N, m), eps, sig)
    err = (g_hat - c).square().sum((-2, -1)).sqrt() / c.square().sum((-2, -1)).sqrt()
    assert float(err.max()) < 0.06, err  # expected ~ sqrt((H*A + 1) / N) = 0.03
    # the variance estimate matches the observed error scale
    assert torch.allclose(gradcap.zo_mean_variance(terms).sqrt(), (c.square().sum((-2, -1)) * (H * A + 1) / N).sqrt(), rtol=0.15)


def test_zo_through_the_rollout_matches_first_order_in_the_smooth_toy():
    """The trainer's switch path end to end on the toy (same starts, same replayed noise): the zeroth-order estimate
    approaches the first-order action gradient where the rollout is smooth."""
    toy, U, das, J, Ois, Gis = _setup(4)
    (g_fo,) = torch.autograd.grad(J.sum(), das)
    top = torch.tensor([0, 7, 13])
    N, sig = 4000, 1e-3
    eps = torch.randn(N, len(top), H, A)
    rep = lambda x: gradcap.replicate(x, N)  # noqa: E731
    Ur = gradcap.replicate(U[:, top].transpose(0, 1), N).transpose(0, 1)
    with torch.no_grad():
        Jp, _, _ = toy.rollout(gradcap.antithetic_shifts(eps, sig), Ur, idx=top, rep=rep)
    g_zo, _ = gradcap.zo_estimate(Jp.view(2, N, len(top)), eps, sig)
    cos = gradcap.cosine(g_zo, g_fo[:, top].transpose(0, 1))
    assert float(cos.min()) > 0.9, cos  # expected ~ sqrt(N / (N + H*A + 1)) = 0.998


def test_cap_norm():
    v = torch.randn(5, H, A)
    capped = gradcap.cap_norm(v, torch.tensor(0.5))
    n = capped.square().sum((-2, -1)).sqrt()
    assert float(n.max()) <= 0.5 + 1e-12
    small = gradcap.cap_norm(v, torch.tensor(1e9))
    assert torch.equal(small, v)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
